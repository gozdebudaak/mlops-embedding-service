// Load test: a fixed number of requests per second, for a fixed time.
//   make loadtest RATE=40 DURATION=2m
//
// The arrival rate is what is set, not the number of callers (an "open"
// model). A new request starts on schedule whether the earlier ones have been
// answered or not, the way shoppers arrive at a shop: nobody waits for the
// person before them to be served. With a fixed number of callers that each
// wait for their answer (a "closed" model), a slow service is sent fewer
// requests, and the test hides the very thing it is looking for.

import { callService, report, virtualUsers } from "./common.js";
import { thresholds } from "./slo.js";

const RATE = Number(__ENV.RATE || 20);
const DURATION = __ENV.DURATION || "1m";

export const options = {
  scenarios: {
    constant_rate: {
      executor: "constant-arrival-rate",
      rate: RATE,
      timeUnit: "1s",
      duration: DURATION,
      ...virtualUsers(RATE),
    },
  },
  thresholds,
  ...report,
};

export default callService;
