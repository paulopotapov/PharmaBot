import { expect, test } from "vitest";
import { short, ticks } from "./charts/LineChart";
import { hours, impact, levelOf, percent, robotRisk } from "./lib";
import { correlation, describe as summarise } from "./pages/Telemetry";

test("remaining life in words", () => {
  expect(hours(719)).toBe("30+ days left");
  expect(hours(240)).toBe("10 days left");
  expect(hours(20.4)).toBe("20 h left");
  expect(percent(null)).toBe("–");
});

test("axis ticks are round numbers inside the range", () => {
  expect(ticks(0, 100)).toEqual([0, 25, 50, 75, 100]);
  expect(ticks(0.21, 0.52, 3).every((t) => t >= 0.21 && t <= 0.53)).toBe(true);
});

test("tick labels stay short", () => {
  expect([0, 0.25, 12.5, 480, 12000].map(short)).toEqual(["0", "0.25", "12.5", "480", "12k"]);
});

test("levels follow the limits of the platform", () => {
  expect(levelOf(700, 0.01)).toBeNull();
  expect(levelOf(300, 0.01)).toBe("warning");
  expect(levelOf(700, 0.2)).toBe("warning");
  expect(levelOf(50, 0.5)).toBe("critical");
});

test("a robot fails when any of its parts fails", () => {
  const part = (risk: number) => ({ risk }) as never;
  expect(robotRisk({ components: { a: part(0.5), b: part(0.5) } })).toBeCloseTo(0.75);
  expect(robotRisk({ components: {} })).toBe(0);
});

test("cost of downtime, before and after acting on predictions", () => {
  const r = impact({ robots: 100, downtimeCost: 10, failureChance: 0.1, failureHours: 24, avoided: 0.5, plannedHours: 8 });
  expect(r).toEqual({ failures: 10, hours: 240, cost: 2400, failuresAfter: 5, hoursAfter: 160, costAfter: 1600 });
});

test("a steady climb is described as a trend, gaps included", () => {
  const x = Array.from({ length: 48 }, (_, i) => i - 47);
  const y = x.map((v, i) => (i === 10 ? null : 5 + v / 24));
  const s = summarise(x, y)!;
  expect(s.perDay).toBeCloseTo(1);
  expect(s.steady).toBeCloseTo(1);
  expect(correlation(y, x.map((v) => -v))).toBeCloseTo(-1);
  expect(summarise(x.slice(0, 5), y.slice(0, 5))).toBeNull();
});
