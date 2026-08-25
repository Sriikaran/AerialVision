import math

class KinematicsAnalyzer:
    def __init__(self, fps=30):
        """
        Initialize the Kinematics Analyzer with stability limits.
        """
        self.fps = fps
        self.track_history = {}  # key: track_id, value: list of (cx, cy)
        self.speed_history = {}  # key: track_id, value: list of raw_speed
        
        # Stability Constants
        self.max_history = 30
        self.smoothing_window = 5
        self.max_speed_px_s = 150.0  # Cap speeds above this
        self.max_jump_px = 100.0     # Discard frames with jumps larger than this

    def update(self, tracks):
        """
        Compute stabilized speed and acceleration for tracked objects.
        """
        results = []

        for track in tracks:
            tid = track["track_id"]
            x1, y1, x2, y2 = track["bbox"]
            
            # Compute centroid
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            # Handle new track IDs
            if tid not in self.track_history:
                self.track_history[tid] = []
                self.speed_history[tid] = []

            hist = self.track_history[tid]
            speed_hist = self.speed_history[tid]

            # Ignore sudden jumps (e.g. tracker glitches)
            if len(hist) > 0:
                last_cx, last_cy = hist[-1]
                jump_dist = math.sqrt((cx - last_cx)**2 + (cy - last_cy)**2)
                if jump_dist > self.max_jump_px:
                    # Discard this frame for this track to prevent spikes
                    continue

            # Store valid history
            hist.append((cx, cy))

            speed = 0.0
            accel = 0.0

            # Only compute speed after 3 frames of history
            if len(hist) >= 3:
                p1 = hist[-2]
                p2 = hist[-1]
                
                # Compute distance
                d = math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
                
                # Compute raw speed
                raw_speed = d * self.fps
                
                # Clamp unrealistic values
                if raw_speed > self.max_speed_px_s:
                    raw_speed = self.max_speed_px_s
                    
                speed_hist.append(raw_speed)

                # Apply smoothing: Average last 5 values
                window = speed_hist[-self.smoothing_window:]
                speed = sum(window) / len(window)

            # Acceleration needs at least 2 speed values
            if len(speed_hist) >= 2:
                # Calculate previous smoothed speed
                prev_window = speed_hist[-self.smoothing_window-1:-1] if len(speed_hist) > 1 else []
                if len(prev_window) > 0:
                    prev_speed = sum(prev_window) / len(prev_window)
                    accel = (speed - prev_speed) * self.fps
                else:
                    accel = (speed_hist[-1] - speed_hist[-2]) * self.fps

            # Keep history short and efficient
            if len(hist) > self.max_history:
                hist.pop(0)
            if len(speed_hist) > self.max_history:
                speed_hist.pop(0)

            results.append({
                "track_id": tid,
                "speed": float(speed),
                "acceleration": float(accel)
            })

        return results
