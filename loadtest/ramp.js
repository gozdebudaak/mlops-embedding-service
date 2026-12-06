// Load test: traffic that grows, stays high and falls again, like the hour
// after a campaign e-mail.
//   make loadtest-ramp PEAK=160
//
//   requests per second
//   PEAK        ________
//              /        \
//   START ____/          \____
//         30s  RAMP HOLD  30s 30s
//
// The rate is set, not the number of callers (see constant-rate.js). The
// run as a whole has to keep the service level objectives: a service with a
// fixed number of pods fails it when PEAK is more than those pods can
// answer; with autoscaling it passes if new pods are ready in time.

import { callService, report, virtualUsers } from "./common.js";
import { thresholds } from "./slo.js";

const START = Number(__ENV.START || 20);
const PEAK = Number(__ENV.PEAK || 100);
const RAMP = __ENV.RAMP || "2m";
const HOLD = __ENV.HOLD || "2m";

export const options = {
  scenarios: {
    ramp: {
      executor: "ramping-arrival-rate",
      startRate: START,
      timeUnit: "1s",
      stages: [
        { target: START, duration: "30s" },
        { target: PEAK, duration: RAMP },
        { target: PEAK, duration: HOLD },
        { target: START, duration: "30s" },
        { target: START, duration: "30s" },
      ],
      ...virtualUsers(PEAK),
    },
  },
  thresholds,
  ...report,
};

export default callService;
