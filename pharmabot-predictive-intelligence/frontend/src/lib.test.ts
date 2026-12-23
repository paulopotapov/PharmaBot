import { expect, test } from "vitest";
import { short, ticks } from "./charts/LineChart";
import { hours } from "./lib";

test("remaining life in words", () => {
  expect(hours(719)).toBe("30+ days left");
  expect(hours(240)).toBe("10 days left");
  expect(hours(20.4)).toBe("20 h left");
});

test("axis ticks are round numbers inside the range", () => {
  expect(ticks(0, 100)).toEqual([0, 25, 50, 75, 100]);
  expect(ticks(0.21, 0.52, 3).every((t) => t >= 0.21 && t <= 0.53)).toBe(true);
});

test("tick labels stay short", () => {
  expect([0, 0.25, 12.5, 480, 12000].map(short)).toEqual(["0", "0.25", "12.5", "480", "12k"]);
});
