// What the load test scripts share: where the requests go and what is in
// them. The settings come from environment variables ("make loadtest ...").

import http from "k6/http";
import { check } from "k6";

const TARGET = __ENV.TARGET || "http://embedding-service.embedding";
const ENDPOINT = __ENV.ENDPOINT || "/predict";
// A caller that has waited this long has given up.
export const TIMEOUT = __ENV.TIMEOUT || "5s";
// "full": name and description, as a product page has them.
// "names": the name only, a much shorter text.
const TEXTS = __ENV.TEXTS || "full";

// Written for this test, in the shape of the catalog: a name of about 16
// characters and a description of about 150.
const PRODUCTS = [
  ["Slim fit jeans", "Five-pocket jeans in washed stretch denim with a regular waist, zip fly and button, and slim legs."],
  ["Ribbed vest top", "Fitted vest top in soft ribbed cotton jersey with a round neckline and narrow shoulder straps."],
  ["Oversized hoodie", "Oversized hoodie in sweatshirt fabric with a soft brushed inside, a lined drawstring hood, dropped shoulders, a kangaroo pocket and ribbing at the cuffs and hem."],
  ["Linen blend shirt", "Regular fit shirt in an airy linen and cotton weave with a turn-down collar, classic front, yoke at the back and a rounded hem."],
  ["Padded bomber jacket", "Bomber jacket in woven fabric with a ribbed collar, zip down the front, side pockets with press-studs, an inner pocket and ribbing at the cuffs and hem. Lined and lightly padded."],
  ["Wrap dress", "Calf-length wrap dress in a crinkled viscose weave with a V-neck, long balloon sleeves with narrow elastication at the cuffs and a tie at the waist."],
  ["Leather ankle boots", "Ankle boots in leather with elastic gores in the sides, a loop at the back, a fabric lining and chunky rubber soles. Heel 4 cm."],
  ["Cotton socks 5-pack", "Socks in a soft cotton blend with elasticated tops."],
  ["Wool blend coat", "Double-breasted coat in a felted wool blend with notch lapels, welt side pockets, a single back vent and a lined inside. Loose fit that leaves room for a thick jumper underneath."],
  ["Seamless sports bra", "Sports bra in fast-drying functional fabric with wide shoulder straps, a racer back and a wide elasticated hem. Medium support, lined at the front with removable inserts."],
  ["High waist leggings", "Leggings in stretch jersey with a high waist and a concealed elasticated waistband."],
  ["Canvas tote bag", "Shopper in sturdy cotton canvas with two handles and an inner compartment with a zip. Unlined."],
  ["Knitted beanie", "Rib-knit hat in a soft wool blend with a turned-up edge."],
  ["Printed T-shirt", "T-shirt in cotton jersey with a printed motif on the front, a ribbed round neckline and a straight-cut hem."],
  ["Pleated midi skirt", "Calf-length skirt in a pleated satin weave with a high elasticated waist. Unlined."],
  ["Chino shorts", "Knee-length shorts in washed cotton twill with a zip fly and button, diagonal side pockets and welt back pockets."],
  ["Matte lipstick", "Creamy lipstick with full colour in one stroke and a matte finish that stays in place for hours. Enriched with shea butter."],
  ["Hydrating face cream", "Light day cream with hyaluronic acid and vitamin E for normal to dry skin. Absorbs quickly, leaves no film and works well under make-up."],
  ["Kids rain jacket", "Rain jacket in windproof, waterproof fabric with taped seams, a detachable hood, a zip with a chin guard, reflective details and a fleece lining."],
  ["Swim shorts", "Swim shorts in a quick-drying weave with an elasticated drawstring waist, side pockets, a back pocket with a hook-and-loop fastener and a mesh lining."],
];

const params = {
  headers: { "Content-Type": "application/json" },
  timeout: TIMEOUT,
};

// One request with the text of a product picked at random.
export function callService() {
  const [name, description] = PRODUCTS[Math.floor(Math.random() * PRODUCTS.length)];
  const body = TEXTS === "names" ? { name } : { name, description };
  const response = http.post(TARGET + ENDPOINT, JSON.stringify(body), params);
  check(response, { "status is 200": (r) => r.status === 200 });
}

// A "virtual user" (VU) carries one request at a time. k6 takes a free one
// for every request it starts, so their number is the number of requests
// that can be on their way at once. If every answer is late by the full
// timeout, that is the rate times the timeout.
export function virtualUsers(rate) {
  return {
    preAllocatedVUs: Math.max(20, rate),
    maxVUs: Number(__ENV.MAX_VUS || Math.max(50, rate * parseInt(TIMEOUT))),
  };
}

export const report = {
  // The answers are not read by the test, only their status.
  discardResponseBodies: true,
  // An average hides the slow requests; the report shows percentiles.
  summaryTrendStats: ["avg", "med", "p(90)", "p(95)", "p(99)", "max"],
};
