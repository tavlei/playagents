// Browser implementation of one Racing lane. The full final state is retained
// for scoring instead of immediately resetting as the batched Python game does.
function drivingState(radius) {
  return { progress: 0, radius, speed: 0, drift: 0, offroad: false, reward: 0 };
}

function driveTick(track, state, steering, throttle) {
  let speed = 0.84 * state.speed + 0.16 * (1 + throttle);
  const drift = 0.62 * state.drift + 0.019 * steering;
  const progress = state.progress + speed;
  const radius = Math.min(1.2, Math.max(0.25, state.radius + drift));
  const i = Math.floor(progress);
  const a = track[i % track.length];
  const road = a + (progress - i) * (track[(i + 1) % track.length] - a);
  const error = Math.abs(radius - road) / 0.115;
  const offroad = error > 1;
  if (offroad) speed *= 0.35;
  const reward = Math.fround(speed - 0.85 * error - 0.04 * steering * steering);
  return { progress, radius, speed, drift, offroad, reward };
}
