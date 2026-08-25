import sys, yaml
sys.path.insert(0, '.')
from stabilization.factory import build_stabilizer, build_stabilizer_by_name, AVAILABLE_STRATEGIES
from stabilization.metrics import SmoothnessMetrics
from stabilization.motion_model import ConstantVelocity, ConstantAccel, build_motion_model
from stabilization.rts_smoother import RTSSmoother
from stabilization.track_state import TrackState, RenderState, track_dict_to_state

print('=== Strategy verification ===')
with open('stabilization/temporal_stabilization.yaml') as f:
    config = yaml.safe_load(f)

dummy_tracks = [{
    'track_id': 1, 'bbox': [100.0, 200.0, 300.0, 400.0],
    'score': 0.87, 'class_id': 0, 'label': 'Aerial Object', 'age': 5
}]

for name in AVAILABLE_STRATEGIES:
    stab = build_stabilizer_by_name(name, config)
    r0 = stab.update(dummy_tracks, frame_idx=0)
    r1 = stab.update(dummy_tracks, frame_idx=1)
    r2 = stab.update([], frame_idx=2)
    bench = stab.get_benchmark()
    lat = bench['avg_latency_us']
    print('  [' + name.ljust(18) + '] OK | avg_lat=' + str(round(lat,1)) + 'us | ghost=' + str(bench['ghost_frames']))

print()
print('=== Named config system ===')
s_prod = build_stabilizer('production')
print('  production  OK:', s_prod)
s_rt = build_stabilizer('realtime')
print('  realtime    OK:', s_rt)
s_bm = build_stabilizer('benchmark')
print('  benchmark   OK:', s_bm)

print()
print('=== MotionModel ===')
cv = ConstantVelocity(process_noise=2.0)
ca = ConstantAccel(process_noise=1.5)
km_cv = cv.init_state(100.0, 200.0)
km_ca = ca.init_state(100.0, 200.0)
km_cv2 = cv.predict(km_cv)
km_ca2 = ca.predict(km_ca)
print('  CV state_dim:', cv.state_dim, '| pos after predict:', cv.get_position(km_cv2))
print('  CA state_dim:', ca.state_dim, '| pos after predict:', ca.get_position(km_ca2))
m = build_motion_model('constant_accel', {'KALMAN_PROCESS_NOISE': 1.5})
print('  Factory CA name:', m.name)

print()
print('=== RTS Smoother ===')
smoother = RTSSmoother({'KALMAN_MOTION_MODEL': 'constant_velocity'})
tracks_seq = [{'track_id': 1, 'bbox': [100+i*5, 200+i*3, 300+i*5, 400+i*3], 'score': 0.9} for i in range(10)]
for i, t in enumerate(tracks_seq):
    smoother.accumulate([t], frame_idx=i)
result = smoother.smooth_all()
print('  RTS frames:', len(result), '| tracks in frame 5:', len(result.get(5, [])))

print()
print('=== TrackState / RenderState ===')
ts = track_dict_to_state(dummy_tracks[0], frame_idx=0)
print('  TrackState cx:', ts.cx, 'cy:', ts.cy, 'area:', ts.area)

print()
print('All Phase 2 checks PASSED!')
