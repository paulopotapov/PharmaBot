// @vitest-environment happy-dom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { Select } from "./Select";
import { Bars, Figure, Tabs } from "./ui";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let host: HTMLElement;
let root: Root;
beforeEach(() => { host = document.body.appendChild(document.createElement("div")); root = createRoot(host); });
afterEach(() => { act(() => root.unmount()); host.remove(); });

const press = (key: string) => act(() => {
  host.querySelector("button")!.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }));
});
const options = ["PB-01", "PB-02", "PB-03"].map((v) => ({ value: v, label: v }));

test("a dropdown works with the keyboard alone and says what is happening", () => {
  const change = vi.fn();
  act(() => root.render(<Select label="Robot" options={options} value="PB-02" onChange={change} />));
  const button = host.querySelector("button")!;
  expect(button.getAttribute("aria-expanded")).toBe("false");
  press("ArrowDown");
  expect(button.getAttribute("aria-expanded")).toBe("true");
  const active = () => document.getElementById(button.getAttribute("aria-activedescendant")!)!.textContent;
  expect(active()).toBe("PB-02");
  press("End");
  expect(active()).toBe("PB-03");
  press("Enter");
  expect(change).toHaveBeenCalledWith("PB-03");
  expect(host.querySelector("ul")).toBeNull();
});

test("Escape closes a dropdown without choosing", () => {
  const change = vi.fn();
  act(() => root.render(<Select label="Robot" options={options} value="PB-01" onChange={change} />));
  press("Enter");
  press("ArrowDown");
  press("Escape");
  expect(host.querySelector("ul")).toBeNull();
  expect(change).not.toHaveBeenCalled();
});

test("inside a form a dropdown submits its value", () => {
  act(() => root.render(<form><Select label="Robot" name="robot" options={options} value="PB-01" /></form>));
  press("Enter");
  press("End");
  press("Enter");
  expect(new FormData(host.querySelector("form")!).get("robot")).toBe("PB-03");
});

test("tabs, figures and bars keep their words", () => {
  const change = vi.fn();
  act(() => root.render(<>
    <Tabs<"a" | "b"> label="Views" tabs={{ a: "First", b: "Second" }} value="a" onChange={change} />
    <Figure label="Healthy" value={6} mark="good" note="2 in repair" />
    <Bars rows={[{ key: "x", label: "Vibration", value: 0 }]} format={(v) => `${v} h`} />
  </>));
  expect(host.querySelector("[aria-pressed=true]")!.textContent).toBe("First");
  act(() => host.querySelectorAll("button")[1].click());
  expect(change).toHaveBeenCalledWith("b");
  expect(host.textContent).toContain("Healthy62 in repair");
  expect(host.textContent).toContain("Vibration0 h");
});
