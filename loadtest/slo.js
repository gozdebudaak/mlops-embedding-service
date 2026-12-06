// The service level objectives (SLO) of the embedding service, as a load
// test checks them. A run that misses one of them fails: k6 exits with an
// error, the Job fails and "make loadtest" fails.
//
//   1. At most 1 % of the requests fail (an error answer, or no answer
//      before the caller gives up).
//   2. 95 % of the requests are answered within 250 ms.
//
// The same two numbers are in the alert rules of the chart
// (templates/prometheusrule.yaml: EmbeddingServiceErrors and
// EmbeddingServiceSlow). The test asks "would this release keep the
// promise?" before it serves anyone; the alerts ask "is the promise being
// kept?" while it does.
//
// 250 ms is one of the bucket limits of the duration histogram of the
// service, so Prometheus can count exactly how many requests were faster.
//
// The duration is that of the requests that were answered. A service that
// refuses requests when it is busy (503) answers those in a millisecond;
// counted in, they would make it look fastest when it turns most callers
// away. They are failures, and the first objective counts them.
//
// These are first values, taken from what one pod was measured to do (see
// "Load test" in the README). Real ones are agreed with the people who own
// the product pages.
export const thresholds = {
  http_req_failed: ["rate<0.01"],
  "http_req_duration{expected_response:true}": ["p(95)<250"],
};
