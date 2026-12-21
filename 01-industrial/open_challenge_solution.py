import os
import time

import numpy as np
import pandas as pd

# ============================================================
# 0. 全局配置
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # 脚本所在目录
TRAIN_FILE = os.path.join(BASE_DIR, "samples_train.csv")
TEST_FILE = os.path.join(BASE_DIR, "samples_test.csv")
PROCESS_FILE = os.path.join(BASE_DIR, "process_hourly.csv")
EVENT_FILE = os.path.join(BASE_DIR, "event_records.csv")
HISTORY_FILE = os.path.join(BASE_DIR, "history.csv")
TEMPLATE_FILE = os.path.join(BASE_DIR, "result_template_提交模板.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "result.csv")

SEED = 42

# 最终混合权重（在镜像验证集上锁定，详见脚本头部说明；全部为确定性组件，
# 不依赖运行间不确定的随机种子，保证不同机器/重复运行结果可复现）
BLEND = {
    "target_duration":   {"h600": 0.7, "ema10": 0.3},   # HistGBR600 + 分产线EMA(半衰期10)
    "target_output":     {"h600": 0.1, "h900": 0.9},    # HistGBR600 + HistGBR900
}
HGB_HP600 = dict(loss="absolute_error", max_iter=600, learning_rate=0.04,
                 max_depth=5, min_samples_leaf=15, l2_regularization=1.0)
HGB_HP900 = dict(loss="absolute_error", max_iter=900, learning_rate=0.03,
                 max_depth=6, min_samples_leaf=10, l2_regularization=1.0)

# 滚动基线参数（混合组件与无模型时的降级方案）
EMA_HALFLIFE = 20
EMA10_HALFLIFE = 10
RECT_MEDIAN_K = 40

# 输出裁剪范围（取自训练标签观测范围，避免病态值）
CLIP = {
    "target_output":   (100.0, 1300.0),
    "target_duration": (36.0, 352.0),
}


# ============================================================
# 1. 工具函数
# ============================================================
def wmape(y_true, y_pred):
    """加权绝对百分比误差 WMAPE = Σ|pred-true| / Σ|true|"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    if mask.sum() == 0:
        return np.nan
    return float(np.abs(y_true[mask] - y_pred[mask]).sum() / np.abs(y_true[mask]).sum())


def _load_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"缺少数据文件：{path}")
    return pd.read_csv(path)


def load_data():
    train = _load_csv(TRAIN_FILE)
    test = _load_csv(TEST_FILE)
    proc = _load_csv(PROCESS_FILE)
    evt = _load_csv(EVENT_FILE)
    hist = _load_csv(HISTORY_FILE)
    for df in (train, test, proc, evt, hist):
        for col in ("reference_time", "timestamp", "event_time", "end_time"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
    # 训练样本自身的历史实绩（aux 字段），仅用于验证实验，不作为测试特征
    train = train.merge(hist[["batch_id", "end_time", "aux_duration_01", "aux_duration_02",
                              "aux_count_01"]], on="batch_id", how="left")
    return train, test, proc, evt, hist


def _try_import_hgb():
    """兼容不同版本 sklearn 的 HistGradientBoostingRegressor 导入"""
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor
    except Exception:
        try:
            import sklearn.experimental.enable_hist_gradient_boosting  # noqa: F401
            from sklearn.ensemble import HistGradientBoostingRegressor
            return HistGradientBoostingRegressor
        except Exception:
            return None


def impute_median_fit(X):
    """用训练矩阵每列中位数填充缺失（仅用训练数据拟合，无信息泄漏）"""
    X = np.asarray(X, dtype=float)
    medians = np.nanmedian(X, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    return np.where(np.isnan(X), medians, X), medians


def impute_median_apply(X, medians):
    """用训练时拟合的中位数填充新矩阵（测试集）"""
    X = np.asarray(X, dtype=float)
    return np.where(np.isnan(X), medians, X)


def fit_hgb(HGB, hp, X, y):
    """拟合 HistGBR；旧版 sklearn（0.21）仅支持 least_squares 时自动回退"""
    losses = [hp["loss"], "least_squares"]
    seen = set()
    for loss in losses:
        if loss in seen:
            continue
        seen.add(loss)
        try:
            params = dict(hp)
            params["loss"] = loss
            m = HGB(random_state=SEED, **params)
            m.fit(X, y)
            return m
        except ValueError as exc:
            if "loss" not in str(exc).lower():
                raise
    raise RuntimeError("HistGradientBoostingRegressor 拟合失败，请检查 sklearn 版本")


# ============================================================
# 2. 特征工程（282 维，全部严格基于 reference_time 之前的数据）
# ============================================================
def build_features(samples, hist, proc, evt):
    """
    对每个样本构造特征向量。历史/过程/事件均按各自时间戳 <= reference_time 过滤。
    向量化实现（前缀和 + searchsorted），速度与可复现性兼顾。
    """
    rt_dt = samples["reference_time"].reset_index(drop=True)
    n = len(samples)
    feats = {}

    # ---- 时间特征 ----
    feats["hour"] = rt_dt.dt.hour.values
    feats["dow"] = rt_dt.dt.dayofweek.values
    feats["dom"] = rt_dt.dt.day.values
    feats["month"] = rt_dt.dt.month.values
    feats["days"] = (rt_dt - rt_dt.min()).dt.total_seconds().values / 86400.0
    feats["line_L1"] = (samples["line_id"].values == "L1").astype(int)

    rt_min = (rt_dt.astype("int64") // 10**9 // 60).values   # 分钟
    rt_sec = (rt_dt.astype("int64") // 10**9).values         # 秒

    # ---- 历史批次滚动特征（分产线 + 全局；仅用 end_time < reference_time） ----
    h = hist.sort_values("end_time").copy()
    h["end_min"] = (h["end_time"].astype("int64") // 10**9 // 60).values
    for line, is_all in (("L1", False), ("L2", False), ("ALL", True)):
        hh = h if is_all else h[h["line_id"] == line]
        em = hh["end_min"].values

        def _cum(col):
            return np.concatenate([[0], np.cumsum(hh[col].values)])

        cum_out = _cum("target_output")
        cum_dur = _cum("target_duration")
        cum_aux1 = _cum("aux_duration_01")
        cum_aux2 = _cum("aux_duration_02")
        cum_auxc = _cum("aux_count_01")

        # 最近 k 个已完成批次的均值（k=1..50 覆盖短期/中期/长期）
        for k in (1, 2, 3, 5, 8, 13, 21, 34, 50):
            iR = np.searchsorted(em, rt_min, side="left")
            iL = np.maximum(iR - k, 0)
            cnt = (iR - iL).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                feats[f"roll{k}_out_{line}"] = np.where(cnt > 0, (cum_out[iR] - cum_out[iL]) / np.maximum(cnt, 1), np.nan)
                feats[f"roll{k}_dur_{line}"] = np.where(cnt > 0, (cum_dur[iR] - cum_dur[iL]) / np.maximum(cnt, 1), np.nan)
                feats[f"roll{k}_aux1_{line}"] = np.where(cnt > 0, (cum_aux1[iR] - cum_aux1[iL]) / np.maximum(cnt, 1), np.nan)
            if not is_all:
                feats[f"roll{k}_aux2_{line}"] = np.where(cnt > 0, (cum_aux2[iR] - cum_aux2[iL]) / np.maximum(cnt, 1), np.nan)
                feats[f"roll{k}_auxc_{line}"] = np.where(cnt > 0, (cum_auxc[iR] - cum_auxc[iL]) / np.maximum(cnt, 1), np.nan)

        # 最近 24h/7d/30d 内完成的批次数
        for winh, lab in ((24, "24h"), (168, "7d"), (720, "30d")):
            iR = np.searchsorted(em, rt_min, side="right")
            iL = np.searchsorted(em, rt_min - winh * 60, side="left")
            feats[f"histcnt_{lab}_{line}"] = (iR - iL).astype(float)

        # 距最近完成批次的时间间隔（小时）与最近批次实绩
        iR = np.searchsorted(em, rt_min, side="left")
        ok = iR > 0
        idx_last = np.maximum(iR, 1) - 1
        gap = np.full(n, np.nan)
        gap[ok] = (rt_min[ok] - em[idx_last[ok]]) / 60.0
        feats[f"lastgap_h_{line}"] = gap
        if not is_all:
            for col, name in (("aux_duration_01", "aux1"), ("aux_duration_02", "aux2"),
                              ("aux_count_01", "auxc"), ("target_output", "out"),
                              ("target_duration", "dur")):
                v = np.full(n, np.nan)
                v[ok] = hh[col].values[idx_last[ok]]
                feats[f"last_{name}_{line}"] = v

    # ---- 小时级过程状态（timestamp <= reference_time） ----
    p = proc.sort_values("timestamp")
    pcols = [c for c in p.columns if c.startswith("process_")]
    pts = (pd.to_datetime(p["timestamp"]).values.astype("int64") // 10**9)
    tot = len(pts)
    iR = np.clip(np.searchsorted(pts, rt_sec, side="right"), 1, tot)
    for c in pcols:                                   # 最近一小时的观测值
        feats[f"plast_{c}"] = p[c].values[iR - 1]
    cums = {c: np.concatenate([[0], np.cumsum(p[c].values)]) for c in pcols}
    sqs = {c: np.concatenate([[0], np.cumsum(p[c].values ** 2)]) for c in pcols}
    for winh, lab in ((24, "24h"), (168, "7d"), (720, "30d")):
        iL = np.searchsorted(pts, rt_sec - winh * 3600, side="left")
        cnt = (iR - iL).astype(float)
        for c in pcols:                                # 窗口内均值与标准差
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = np.where(cnt > 0, (cums[c][iR] - cums[c][iL]) / np.maximum(cnt, 1), np.nan)
                m2 = np.where(cnt > 0, (sqs[c][iR] - sqs[c][iL]) / np.maximum(cnt, 1), np.nan)
            feats[f"pmean_{lab}_{c}"] = mean
            feats[f"pstd_{lab}_{c}"] = np.where(cnt > 1, np.sqrt(np.maximum(m2 - mean ** 2, 0)), 0.0)

    # ---- 事件记录（event_time <= reference_time） ----
    e = evt.sort_values("event_time")
    ets_sec = (pd.to_datetime(e["event_time"]).values.astype("int64") // 10**9)
    for winh, lab in ((6, "6h"), (24, "24h"), (72, "3d"), (168, "7d"), (720, "30d")):
        iRe = np.searchsorted(ets_sec, rt_sec, side="right")
        iLe = np.searchsorted(ets_sec, rt_sec - winh * 3600, side="left")
        feats[f"evt_cnt_{lab}"] = (iRe - iLe).astype(float)
    iRe = np.searchsorted(ets_sec, rt_sec, side="left")
    ok = iRe > 0
    idx_last = np.maximum(iRe, 1) - 1
    ecols = [c for c in e.columns if c.startswith("event_f")]
    for c in ecols:                                    # 最近事件取值 + 近期均值
        vals = e[c].values
        lastv = np.full(n, np.nan)
        lastv[ok] = vals[idx_last[ok]]
        feats[f"evt_last_{c}"] = lastv
        cum_e = np.concatenate([[0], np.cumsum(vals)])
        for k in (5, 20, 50):
            iLk = np.maximum(iRe - k, 0)
            cntk = (iRe - iLk).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                feats[f"evt_mean{k}_{c}"] = np.where(cntk > 0, (cum_e[iRe] - cum_e[iLk]) / np.maximum(cntk, 1), np.nan)

    return pd.DataFrame(feats)


# ============================================================
# 3. 分产线滚动预测器（降级/基线）
# ============================================================
def rolling_predict(samples, hist, col, mode, k=RECT_MEDIAN_K, halflife=EMA_HALFLIFE):
    """
    对每个样本，按同产线、仅用 end_time < reference_time 的已完成批次，
    计算 EMA(指数加权均值) 或 滚动中位数。
    """
    h = hist.sort_values("end_time").copy()
    h["end_min"] = (h["end_time"].astype("int64") // 10**9 // 60).values
    rt_min = (samples["reference_time"].astype("int64") // 10**9 // 60).values
    line_ids = samples["line_id"].values
    n = len(samples)
    out = np.full(n, np.nan)
    for line in sorted(h["line_id"].unique()):
        hh = h[h["line_id"] == line].sort_values("end_min")
        em = hh["end_min"].values
        ys = hh[col].values
        m = np.where(line_ids == line)[0]
        if len(m) == 0:
            continue
        idx = np.searchsorted(em, rt_min[m], side="left")
        for j, i in enumerate(idx):
            if i == 0:
                continue
            if mode == "ema":
                w = 0.5 ** (np.arange(i)[::-1] / halflife)
                out[m[j]] = np.sum(ys[:i] * w) / np.sum(w)
            elif mode == "rect_median":
                out[m[j]] = np.median(ys[max(0, i - k):i])
            else:
                raise ValueError(f"unknown mode: {mode}")
    return out


# ============================================================
# 4. 镜像测试场景验证（history 冻结 → 模拟测试期特征形态）
# ============================================================
def mimic_validate(train, hist, proc, evt):
    """
    测试期特征形态：history 在 2024-11-01 01:04 后冻结，过程/事件特征仍逐样本变化。
    镜像验证 1：history 冻结 2024-09-30 23:59，训练 <10-01，验证 10 月（最接近测试）；
    镜像验证 2：history 冻结 2024-08-31 23:59，训练 <09-01，验证 9 月（稳健性检查）。
    对每个目标，若模型混合方案在验证集上劣于滚动基线，则自动降级到更优的滚动基线
    （保证在 sklearn 版本老旧、模型退化时仍输出高质量结果）。
    返回每个目标的 WMAPE 报告。
    """
    report = {}
    folds = (
        ("mimic-A", pd.Timestamp("2024-09-30 23:59:59"), pd.Timestamp("2024-10-01")),
        ("mimic-B", pd.Timestamp("2024-08-31 23:59:59"), pd.Timestamp("2024-09-01")),
    )
    HGB = _try_import_hgb()

    for tag, freeze, val_start in folds:
        hist_freeze = hist[hist["end_time"] <= freeze].copy()
        tr = train[train["reference_time"] < val_start].reset_index(drop=True)
        va = train[train["reference_time"] >= val_start].reset_index(drop=True)
        if len(va) == 0:
            continue
        print(f"\n[验证:{tag}] history 冻结于 {freeze.date()} | 训练 n={len(tr)} | 验证 n={len(va)}")

        F_tr = build_features(tr, hist_freeze, proc, evt)
        F_va = build_features(va, hist_freeze, proc, evt)
        X_tr, medians = impute_median_fit(F_tr.values.astype(float))
        X_va = impute_median_apply(F_va.values.astype(float), medians)
        feat_cols = list(F_tr.columns)

        fold_row = {"n_val": len(va)}
        for target in ("target_output", "target_duration"):
            y_tr = tr[target].values.astype(float)
            y_va = va[target].values.astype(float)

            # 滚动基线
            p_ema = rolling_predict(va, hist_freeze, target, "ema")
            p_med = rolling_predict(va, hist_freeze, target, "rect_median")
            w_ema = wmape(y_va, p_ema)
            w_med = wmape(y_va, p_med)
            w_best_roll = min(w_ema, w_med)

            # 模型混合方案（确定性组件）
            p_model = None
            if HGB is not None:
                m600 = fit_hgb(HGB, HGB_HP600, X_tr, y_tr)
                p_h600 = m600.predict(X_va)
                if target == "target_output":
                    m900 = fit_hgb(HGB, HGB_HP900, X_tr, y_tr)
                    p_h900 = m900.predict(X_va)
                    p_model = BLEND[target]["h600"] * p_h600 + BLEND[target]["h900"] * p_h900
                else:
                    p_ema10 = rolling_predict(va, hist_freeze, target, "ema", halflife=EMA10_HALFLIFE)
                    p_model = BLEND[target]["h600"] * p_h600 + BLEND[target]["ema10"] * p_ema10
                w_model = wmape(y_va, p_model)
            else:
                w_model = np.inf
                print("[提示] 未检测到 scikit-learn，预测将仅使用滚动基线")

            # 降级规则：模型劣于滚动基线 → 用更优的滚动基线
            use_model = w_model < w_best_roll - 1e-4
            roll_choice = "ema" if w_ema <= w_med else "med"
            p_final = p_model if use_model else (p_ema if roll_choice == "ema" else p_med)
            w_final = wmape(y_va, p_final)

            fold_row[target] = {
                "ema": w_ema, "rect_median": w_med, "model": w_model,
                "use_model": bool(use_model), "roll_choice": roll_choice, "final": w_final,
            }
            print(f"[验证:{tag}] {target}: EMA={w_ema:.4f} | 滚动中位数={w_med:.4f} | "
                  f"模型混合={w_model:.4f} | 最终方案={'模型' if use_model else roll_choice} = {w_final:.4f}")
        report[tag] = fold_row
    return report, feat_cols


# ============================================================
# 5. 主流程：验证 → 训练 → 预测 → 提交
# ============================================================
def main():
    t0 = time.time()
    print("=" * 72)
    print("开放算法挑战（v2 高指标版）：连续工业过程双目标预测")
    print("=" * 72)

    train, test, proc, evt, hist = load_data()
    print(f"[数据] 训练 {len(train)} | 测试 {len(test)} | 过程 {len(proc)} | "
          f"事件 {len(evt)} | 历史 {len(hist)}")

    # ---- 5.1 镜像验证（最接近测试的特征形态） ----
    report, feat_cols = mimic_validate(train, hist, proc, evt)
    try:
        w_out = report["mimic-A"]["target_output"]["final"]
        w_dur = report["mimic-A"]["target_duration"]["final"]
        score = 100.0 * (1.0 - 0.5 * w_out - 0.5 * w_dur)
        print(f"\n[验证:mimic-A 期望得分] Score = 100×(1−0.5×{w_out:.4f}−0.5×{w_dur:.4f}) = {score:.2f}")
    except KeyError:
        pass

    # ---- 5.2 用全部训练数据重建最终模型 ----
    HGB = _try_import_hgb()
    print("\n[训练] 使用全部训练数据 + 全量历史特征重建模型 ...")
    F_train_all = build_features(train, hist, proc, evt)
    X_train_all, medians_all = impute_median_fit(F_train_all.values.astype(float))

    final_models = {}
    if HGB is not None:
        for target in ("target_output", "target_duration"):
            y_all = train[target].values.astype(float)
            final_models[(target, "h600")] = fit_hgb(HGB, HGB_HP600, X_train_all, y_all)
            if target == "target_output":
                final_models[(target, "h900")] = fit_hgb(HGB, HGB_HP900, X_train_all, y_all)

    # ---- 5.3 测试集特征与预测 ----
    print("[预测] 构建测试集特征并预测 ...")
    F_test = build_features(test, hist, proc, evt)
    X_test = impute_median_apply(F_test.values.astype(float), medians_all)
    assert list(F_test.columns) == feat_cols, "训练/测试特征列不一致！"

    pred = {}
    for target in ("target_output", "target_duration"):
        p_ema = rolling_predict(test, hist, target, "ema")
        p_med = rolling_predict(test, hist, target, "rect_median")
        use_model = bool(report["mimic-A"][target]["use_model"])
        if use_model and HGB is not None:
            p_h600 = final_models[(target, "h600")].predict(X_test)
            if target == "target_output":
                p_h900 = final_models[(target, "h900")].predict(X_test)
                p = BLEND[target]["h600"] * p_h600 + BLEND[target]["h900"] * p_h900
            else:
                p_ema10 = rolling_predict(test, hist, target, "ema", halflife=EMA10_HALFLIFE)
                p = BLEND[target]["h600"] * p_h600 + BLEND[target]["ema10"] * p_ema10
        else:
            # 模型不可用或验证显示模型更差 → 沿用验证集上更优的滚动基线
            roll_choice = report["mimic-A"][target].get("roll_choice", "ema")
            p = p_ema if roll_choice == "ema" else p_med
        lo, hi = CLIP[target]
        p = np.clip(p, lo, hi)
        pred[target] = np.round(p, 3)
        nan_mask = np.isnan(pred[target])
        if nan_mask.any():
            fallback = float(np.nanmedian(train[target].values))
            pred[target][nan_mask] = fallback
            print(f"[提示] {target} 有 {nan_mask.sum()} 个缺失预测，已回退中位数 {fallback}")

    # ---- 5.4 写出提交文件并校验 ----
    result = pd.DataFrame({
        "sample_id": test["sample_id"].values,
        "pred_output": pred["target_output"],
        "pred_duration": pred["target_duration"],
    })
    result.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    template = pd.read_csv(TEMPLATE_FILE)
    assert list(result.columns) == list(template.columns), "列名与模板不一致"
    assert len(result) == len(template), f"行数不一致：{len(result)} vs {len(template)}"
    assert (result["sample_id"].values == template["sample_id"].values).all(), "sample_id 顺序不一致"
    assert result.isna().sum().sum() == 0, "存在缺失值"
    assert result.duplicated(subset=["sample_id"]).sum() == 0, "存在重复 sample_id"

    print(f"\n[完成] 已生成提交文件：{OUTPUT_FILE}")
    print(f"[校验] {len(result)} 行，sample_id 与模板完全一致，无缺失、无重复")
    print(f"[预览]\n{result.head(3).to_string(index=False)}")
    print(f"[耗时] {time.time() - t0:.1f} 秒")
    return result


if __name__ == "__main__":
    main()
