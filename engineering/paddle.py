"""Paddle ONNX detection on overlapping tiles and batched CTC decoding."""

import time

import cv2
import numpy as np
import onnxruntime as rt
import pyclipper
import yaml
from models import FILES, verify


def create(folder, cuda=False):
    for name, (_, _, sha) in FILES.items():
        verify(folder / name, sha)
    providers = ["CPUExecutionProvider"]
    if cuda:
        if "CUDAExecutionProvider" not in rt.get_available_providers():
            raise RuntimeError("Install onnxruntime-gpu for CUDA")
        providers.insert(
            0, ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})
        )

    def session(k):
        so = rt.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        return rt.InferenceSession(str(folder / k), so, providers=providers)

    det = session("det.onnx")
    rec = session("rec.onnx")
    abc = (
        [""]
        + yaml.safe_load((folder / "rec.yml").read_text("utf8"))["PostProcess"][
            "character_dict"
        ]
        + [" "]
    )

    def boxes(img):
        v = (
            img.astype("f")[None, None, :, :] / 255.0
            - np.array([0.485, 0.456, 0.406], "f")[None, :, None, None]
        ) / np.array([0.229, 0.224, 0.225], "f")[None, :, None, None]
        r = det.run(None, {det.get_inputs()[0].name: v})[0][0, 0]
        for cnt in cv2.findContours(
            np.uint8(r > 0.2), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )[0][:3000]:
            b = cv2.minAreaRect(cnt)
            w, h = b[1]
            if min(w, h) < 3:
                continue
            p = cv2.boxPoints(b)
            x, y, ww, hh = cv2.boundingRect(p)
            x = max(x, 0)
            y = max(y, 0)
            raw = r[y : y + hh, x : x + ww]
            mask = np.zeros(raw.shape, np.uint8)
            cv2.fillPoly(mask, [np.int32(p - [x, y])], 1)
            sc = cv2.mean(raw, mask=mask)[0]
            if sc < 0.45:
                continue
            pc = pyclipper.PyclipperOffset()
            pc.AddPath(
                np.int32(p * 10).tolist(),
                pyclipper.JT_ROUND,
                pyclipper.ET_CLOSEDPOLYGON,
            )
            ex = pc.Execute(14 * w * h / (2 * (w + h)))
            if len(ex) != 1:
                continue
            pts = cv2.boxPoints(cv2.minAreaRect(np.float32(ex[0]) / 10))
            k = np.argmin(pts.sum(1))
            pts = np.roll(pts, -k, 0)
            if pts[1, 0] < pts[3, 0]:
                pts = pts[[0, 3, 2, 1]]
            yield pts, sc

    def crop(im, q):
        p = np.float32(q)
        w, h = [max(2, round(np.linalg.norm(d))) for d in [p[1] - p[0], p[2] - p[1]]]
        M = cv2.getPerspectiveTransform(p, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        b = cv2.warpPerspective(im, M, (w, h), borderValue=255)
        if h > w * 1.35:
            b = cv2.rotate(b, cv2.ROTATE_90_CLOCKWISE)
        return b

    def read(arr):
        out = [None] * len(arr)
        order = sorted(range(len(arr)), key=lambda i: arr[i].shape[1] / arr[i].shape[0])
        for j in range(0, len(order), 12):
            ix = order[j : j + 12]
            ws = [
                min(1600, max(8, round(48 * arr[i].shape[1] / arr[i].shape[0])))
                for i in ix
            ]
            batch = np.zeros(
                (len(ix), 3, 48, max(160, ((max(ws) + 63) // 64) * 64)), "f"
            )
            for l, (i, w) in enumerate(zip(ix, ws)):
                batch[l, :, :, :w] = cv2.resize(arr[i], (w, 48)).astype("f") / 127.5 - 1
            logits = rec.run(None, {rec.get_inputs()[0].name: batch})[0]
            for i, s in zip(ix, logits):
                v = s.argmax(1)
                m = (v != 0) & (v != np.r_[0, v[:-1]])
                out[i] = (
                    "".join(abc[j] for j in v[m]).strip(),
                    float(s.max(1)[m].mean()) if m.any() else 0.0,
                )
        return out

    def run(im, scale):
        H, W = im.shape

        t = time.time()
        res = []
        size = 1152
        pad = 128
        for y in range(0, H, size):
            for x in range(0, W, size):
                yy = max(0, y - pad)
                xx = max(0, x - pad)
                q = im[yy : y + size + pad, xx : x + size + pad]
                if q.min() >= 246:
                    continue
                h, w = q.shape
                ah = max(32, round(h * scale / 32) * 32)
                aw = max(32, round(w * scale / 32) * 32)
                for p, sc in boxes(cv2.resize(q, (aw, ah))):
                    pt = p * [w / aw, h / ah] + [xx, yy]
                    cx, cy = pt.mean(0)
                    if x <= cx < min(W, x + size) and y <= cy < min(H, y + size):
                        res.append(dict(p=pt.tolist(), det=sc))
            print(scale, y, len(res), round(time.time() - t, 1))
        arr = [crop(im, o["p"]) for o in res]
        fwd = read(arr)
        rev = read([a[::-1, ::-1] for a in arr])
        for o, (s, c), (r, u) in zip(res, fwd, rev):
            if u > c + 0.08:
                s, c = r, u
                o["p"] = o["p"][2:] + o["p"][:2]
            o.update(s=s, conf=c)
        return res

    return run, read
