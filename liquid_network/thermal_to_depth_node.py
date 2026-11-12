#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import torch
import numpy as np
import cv2
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from model import get_model
from collections import deque, OrderedDict


class ThermalDepthNode:
    def __init__(self):
        rospy.init_node('thermal')

        # -------- Params --------
        self.image_topic   = rospy.get_param("~image_topic", "/flir_boson/image_raw")
        self.model_path    = rospy.get_param("~model_path", "checkpoints/eff_liq_rat_64/best_model_ema.pt")
        self.encoder       = rospy.get_param("~encoder", "efficientnet_b0")
        self.out_W         = int(rospy.get_param("~W", 320))
        self.out_H         = int(rospy.get_param("~H", 256))

        # Keep train/test preprocessing consistent
        self.prenorm       = bool(int(rospy.get_param("~prenorm", 1)))

        # Visualization toggles
        self.pub_prenorm_vis = bool(int(rospy.get_param("~pub_prenorm_vis", 1)))  # prenorm + edge overlay
        self.pub_norm_vis    = bool(int(rospy.get_param("~pub_norm_vis", 1)))     # percentile colorized
        self.pub_raw_vis     = bool(int(rospy.get_param("~pub_raw_vis", 1)))      # raw percentile (HOT)

        # Percentile range (per-frame normalization)
        self.percent_low   = float(rospy.get_param("~percent_low", 5.0))
        self.percent_high  = float(rospy.get_param("~percent_high", 95.0))

        # EMA smoothing for prenorm viz
        self.smooth_alpha  = float(rospy.get_param("~smooth_alpha", 0.1))

        # Sequence settings
        self.seq_len       = int(rospy.get_param("~seq_len", 5))
        self.stride        = int(rospy.get_param("~stride", 1))
        self.warmup_frames = int(rospy.get_param("~warmup_frames", self.seq_len))
        self.reset_timeout = float(rospy.get_param("~reset_timeout", 1.0))

        # Liquid hyperparameters (must match checkpoint)
        self.temporal_ch   = int(rospy.get_param("~temporal_ch", 128))
        self.liquid_hidden = int(rospy.get_param("~liquid_hidden", 64))

        self.bridge = CvBridge()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cudnn.benchmark = True

        # -------- Model (Liquid) --------
        try:
            self.model = get_model(
                pretrained=False, num_channel=1,
                encoder_variant=self.encoder,
                sequence=True, temporal_ch=self.temporal_ch,
                use_prenorm=self.prenorm,
                liquid_hidden=self.liquid_hidden
            )
        except TypeError:
            # Backward-compat signature
            self.model = get_model(
                pretrained=False, num_channel=1,
                encoder_variant=self.encoder,
                sequence=True, use_prenorm=self.prenorm,
                temporal_mode="liquid",
                liquid_hidden=self.liquid_hidden
            )

        self._load_weights_safe(self.model_path)
        self.model.to(self.device).eval()

        # -------- State (sequence buffer + EMA) --------
        self.buffer = deque(maxlen=self.seq_len)   # (H,W) float32 in [0,1]
        self.last_stamp = None
        self.prev_p5 = None
        self.prev_p95 = None

        # -------- IO --------
        self.sub = rospy.Subscriber(self.image_topic, Image, self.callback,
                                    queue_size=1, buff_size=2**24)
        self.pub_depth   = rospy.Publisher("~depth", Image, queue_size=1)
        self.pub_prenorm = rospy.Publisher("~prenorm", Image, queue_size=1)             # mono8 overlay
        self.pub_norm    = rospy.Publisher("~thermal_normalized", Image, queue_size=1)  # bgr8 inferno
        self.pub_thermal = rospy.Publisher("~thermal_8bit", Image, queue_size=1)        # bgr8 HOT

        try:
            from std_srvs.srv import Empty, EmptyResponse
            self.srv_reset = rospy.Service("~reset", Empty, self._srv_reset)
        except Exception:
            self.srv_reset = None

        rospy.loginfo(
            "[ThermalDepth] Ready (Liquid, prenorm=%s). Encoder=%s, T=%d, temporal_ch=%d, hidden=%d",
            str(self.prenorm), self.encoder, self.seq_len, self.temporal_ch, self.liquid_hidden
        )

    # -------- Safe checkpoint loading --------
    def _load_weights_safe(self, path):
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)  # PyTorch>=2.4
        except TypeError:
            ckpt = torch.load(path, map_location="cpu")

        if isinstance(ckpt, dict):
            if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
                sd = ckpt["state_dict"]
            elif "model" in ckpt and isinstance(ckpt["model"], dict):
                sd = ckpt["model"]
            else:
                sd = ckpt
        else:
            sd = ckpt

        clean = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in sd.items())
        msd = self.model.state_dict()
        filtered = {k: v for k, v in clean.items() if k in msd and msd[k].shape == v.shape}

        skipped = sorted(set(clean.keys()) - set(filtered.keys()))
        if skipped:
            rospy.logwarn("Partial load: %d keys skipped due to shape mismatch (e.g., %s)",
                          len(skipped), skipped[0])

        missing, unexpected = self.model.load_state_dict(filtered, strict=False)
        if missing:
            rospy.logwarn("Missing keys after load: %s", list(missing)[:5])
        if unexpected:
            rospy.logwarn("Unexpected keys after load: %s", list(unexpected)[:5])

    # -------- Utilities --------
    @staticmethod
    def preprocess_thermal(cv_img_mono16):
        # Boson 14-bit inside mono16 ⇒ shift to 14-bit then scale to [0,1]
        raw14 = (cv_img_mono16 >> 2).astype(np.float32)
        
        return raw14 / 16383.0

    def _srv_reset(self, _req):
        self.buffer.clear()
        self.prev_p5 = self.prev_p95 = None
        rospy.loginfo("[ThermalDepth] Sequence buffer + EMA reset.")
        from std_srvs.srv import EmptyResponse
        return EmptyResponse()

    def _percentile_norm_to_color(self, img01, p_lo=None, p_hi=None,
                                  cmap=cv2.COLORMAP_INFERNO, invert=True):
        arr = img01.astype(np.float32)
        if p_lo is None or p_hi is None:
            p_lo, p_hi = np.percentile(arr, [self.percent_low, self.percent_high])
        arr = np.clip((arr - p_lo) / (p_hi - p_lo + 1e-8), 0, 1)
        if invert:
            arr = 1.0 - arr
        arr8 = (arr * 255).astype(np.uint8)
        return cv2.applyColorMap(arr8, cmap)

    # -------- Main callback --------
    def callback(self, msg):
        try:
            # Reset buffer on long gaps
            if self.last_stamp is not None:
                dt = (msg.header.stamp - self.last_stamp).to_sec()
                if dt > self.reset_timeout:
                    self.buffer.clear()
                    self.prev_p5 = self.prev_p95 = None
            self.last_stamp = msg.header.stamp

            # ROS Image mono16 → [0,1] → resize
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono16")
            thermal01 = self.preprocess_thermal(cv_img)
            thermal_rs = cv2.resize(thermal01, (self.out_W, self.out_H), interpolation=cv2.INTER_NEAREST)
            

            # Sequence buffer
            self.buffer.append(thermal_rs)

            # Wait for warmup
            if len(self.buffer) < max(1, self.warmup_frames):
                return

            # Model input: (1,T,1,H,W)
            seq = np.stack(list(self.buffer), axis=0)[::self.stride]  # T',H,W
            x = torch.from_numpy(seq[None, :, None, :, :]).to(self.device, dtype=torch.float32)

            with torch.no_grad():
                out = self.model(x, decode_all=False)  # last frame is enough for streaming
                if isinstance(out, (tuple, list)) and len(out) >= 2:
                    pred_list, x_norm_last = out[0], out[1]
                else:
                    pred_list, x_norm_last = out, None

            depth = pred_list[0] if isinstance(pred_list, list) else pred_list
            if depth.dim() == 4:
                depth = depth.squeeze(0)
            depth_np = depth.squeeze(0).detach().cpu().numpy().astype(np.float32)

            # Publish depth
            depth_msg = self.bridge.cv2_to_imgmsg(depth_np, encoding="32FC1")
            depth_msg.header = msg.header
            self.pub_depth.publish(depth_msg)

            # Prenorm + edge overlay (mono8)
            if self.prenorm and self.pub_prenorm_vis and (x_norm_last is not None):
                xnl = x_norm_last
                if torch.is_tensor(xnl):
                    xnl = xnl.detach().cpu().numpy()
                xnl = np.asarray(xnl, dtype=np.float32).squeeze()

                # Percentiles with EMA smoothing
                p5, p95 = np.percentile(xnl, [10, 90])
                if self.prev_p5 is None:
                    self.prev_p5, self.prev_p95 = p5, p95
                else:
                    a = self.smooth_alpha
                    self.prev_p5  = (1.0 - a) * self.prev_p5  + a * p5
                    self.prev_p95 = (1.0 - a) * self.prev_p95 + a * p95
                p5_s, p95_s = self.prev_p5, self.prev_p95
                norm = np.clip((xnl - p5_s) * 255.0 / (p95_s - p5_s + 1e-8), 0, 255).astype(np.uint8)

                # Denoise
                #base = cv2.bilateralFilter(norm, d=7, sigmaColor=75, sigmaSpace=75)
                base = norm

                # Edge mask: CLAHE → Scharr → Closing
                clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
                base_clahe = clahe.apply(base)
                gx = cv2.Scharr(base_clahe, cv2.CV_32F, 1, 0)
                gy = cv2.Scharr(base_clahe, cv2.CV_32F, 0, 1)
                mag = cv2.magnitude(gx, gy)
                scharr = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                kernel = np.ones((3, 3), np.uint8)
                edges = cv2.morphologyEx(scharr, cv2.MORPH_CLOSE, kernel, iterations=1)

                # Overlay
                overlay = cv2.addWeighted(base, 1.0, edges, 0.35, 0)

                prenorm_msg = self.bridge.cv2_to_imgmsg(overlay, encoding="mono8")
                prenorm_msg.header = msg.header
                self.pub_prenorm.publish(prenorm_msg)

            # Percentile-normalized thermal (bgr8, INFERNO)
            if self.pub_norm_vis:
                norm_color = self._percentile_norm_to_color(thermal_rs, cmap=cv2.COLORMAP_INFERNO, invert=True)
                norm_msg = self.bridge.cv2_to_imgmsg(norm_color, encoding="bgr8")
                norm_msg.header = msg.header
                self.pub_norm.publish(norm_msg)

            # Raw thermal (bgr8, HOT)
            if self.pub_raw_vis:
                raw14 = (cv_img >> 2).astype(np.float32)
                p2, p98 = np.percentile(raw14, [self.percent_low, self.percent_high])
                raw_vis = np.clip((raw14 - p2) / (p98 - p2 + 1e-8), 0, 1)
                raw8 = (raw_vis * 255).astype(np.uint8)
                raw8 = cv2.resize(raw8, (self.out_W, self.out_H), interpolation=cv2.INTER_NEAREST)
                raw_color = cv2.applyColorMap(raw8, cv2.COLORMAP_HOT)
                raw_msg = self.bridge.cv2_to_imgmsg(raw_color, encoding="bgr8")
                raw_msg.header = msg.header
                self.pub_thermal.publish(raw_msg)

        except Exception as e:
            rospy.logerr("[ThermalDepth] Error: %s", str(e))
            self.buffer.clear()
            self.prev_p5 = self.prev_p95 = None


if __name__ == "__main__":
    try:
        node = ThermalDepthNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
