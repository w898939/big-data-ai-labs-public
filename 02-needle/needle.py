"""Needle localization for the fixed camera in the supplied image sequence."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


def attachment_center(gray):
    blurred = cv2.GaussianBlur(gray[420:535, 1100:1220], (0, 0), 2.0)
    _, _, location, _ = cv2.minMaxLoc(blurred)
    px, py = location[0] + 1100, location[1] + 420
    yy, xx = np.mgrid[py-16:py+17, px-16:px+17]
    weights = np.maximum(100 - gray[py-16:py+17, px-16:px+17], 0)
    weights *= np.exp(-((xx-px)**2 + (yy-py)**2) / 200)
    if weights.sum() < 1:
        raise ValueError('Dark attachment could not be localized')
    return np.array([(weights*xx).sum(), (weights*yy).sum()]) / weights.sum()


def shaft_direction(gray, center):
    angles, offsets = np.meshgrid(np.deg2rad(np.arange(128, 150.01, 1)),
                                 np.arange(-18, 9, 1), indexing='ij')
    angles, offsets = angles.ravel(), offsets.ravel()
    u = np.column_stack((np.cos(angles), np.sin(angles)))
    v = np.column_stack((-u[:, 1], u[:, 0]))
    starts = center + offsets[:, None] * v
    t = np.arange(30, 191, dtype=np.float32)
    points = starts[:, None, :] + u[:, None, :] * t[None, :, None]

    def sample(delta):
        xy = points + delta * v[:, None, :]
        return cv2.remap(gray, xy[:, :, 0].astype(np.float32),
                         xy[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)

    response = (sample(-4) + sample(4))/2 - (sample(-.5) + sample(.5))/2
    scores = np.mean(np.clip(response[:, 30:61], -10, 20), axis=1)
    i = int(np.argmax(scores))
    return starts[i], u[i], float(scores[i])


def locate_proximal_tip(image, center, direction, template):
    expected = center - 120 * direction
    x, y = np.rint(expected - [50, 50]).astype(int)
    roi = image[y:y+100, x:x+100]
    if roi.shape[:2] != (100, 100):
        raise ValueError('Proximal tip search falls outside the image')
    response = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, location = cv2.minMaxLoc(response)
    point = np.array([x+location[0]+17, y+location[1]+10], dtype=float)
    return point, float(score)


def trace_contact(gray, start, direction):
    normal = np.array([-direction[1], direction[0]])
    t = np.arange(50, 181, dtype=np.float32)
    offsets = np.arange(-10, 10.01, .5)
    xy = start + t[:, None, None]*direction + offsets[None, :, None]*normal

    def sample(delta):
        points = xy + delta * normal
        return cv2.remap(gray, points[:, :, 0].astype(np.float32),
                         points[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)

    response = (sample(-4) + sample(4))/2 - (sample(-.5) + sample(.5))/2
    scores = response.copy()
    back = np.zeros(response.shape, dtype=int)
    columns = np.arange(len(offsets))
    penalty = .5 * (offsets[:, None] - offsets[None, :])**2
    penalty[abs(offsets[:, None] - offsets[None, :]) > 1.5] = 1e6
    scores[0] -= .05 * offsets**2
    for i in range(1, len(t)):
        candidates = scores[i-1][:, None] - penalty
        previous = candidates.argmax(axis=0)
        back[i] = previous
        scores[i] += candidates[previous, columns]
    path = np.zeros(len(t), dtype=int)
    path[-1] = scores[-1].argmax()
    for i in range(len(t)-1, 0, -1):
        path[i-1] = back[i, path[i]]
    ridge = response[np.arange(len(t)), path]
    smoothed = gaussian_filter1d(ridge, 1.5)
    costs = []
    for end in range(68, 156):
        before = smoothed[(t >= 65) & (t <= end)]
        after = smoothed[(t > end) & (t <= 175)]
        m1, m2 = before.mean(), after.mean()
        cost = np.sum((before-m1)**2) + np.sum((after-m2)**2)
        if m1 < m2:
            cost += 10000
        costs.append(cost)
    end = 68 + int(np.argmin(costs))
    i = int(end-t[0])
    point = xy[i, path[i]]
    return point, float(end), ridge, offsets[path]


def measure(image, template):
    if image is None or image.shape != (1080, 1920, 3):
        raise ValueError('Expected a readable 1920 x 1080 color image')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    band = attachment_center(gray)
    origin, direction, line_score = shaft_direction(gray, band)
    tip, tip_score = locate_proximal_tip(image, band, direction, template)
    contact, length, profile, offsets = trace_contact(gray, origin, direction)
    proximal = float(np.linalg.norm(tip-band))
    distal = float(np.linalg.norm(contact-band))
    if not 75 < proximal < 165:
        raise ValueError('Implausible proximal reference length')
    return {
        'attachment_xy': band.tolist(), 'proximal_tip_xy': tip.tolist(),
        'skin_contact_xy': contact.tolist(), 'direction': direction.tolist(),
        'proximal_length_px': proximal, 'distal_length_px': distal,
        'length_ratio': distal/proximal, 'tip_match_score': tip_score,
        'shaft_line_score': line_score, 'shaft_endpoint_distance_px': length,
        'ridge_profile': profile.tolist(), 'ridge_offsets': offsets.tolist(),
    }
