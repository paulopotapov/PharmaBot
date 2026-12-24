import { type KeyboardEvent, useEffect, useId, useRef, useState } from "react";
import type { Mark } from "./ui";

export interface Option { value: string; label: string; /** Coloured dot, always next to a readable label. */ mark?: Mark; note?: string }

/** Single-choice dropdown after the ARIA "select-only combobox" pattern. */
export function Select({ label, options, value, onChange, inline, name }: {
  label: string; options: Option[]; value: string; onChange?: (v: string) => void; inline?: boolean;
  /** Set inside a form: the choice is submitted under this name. */ name?: string;
}) {
  const [own, setOwn] = useState(value);
  const chosen = onChange ? value : own;
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const root = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const typed = useRef({ text: "", at: 0 });
  const id = useId();
  const current = Math.max(0, options.findIndex((o) => o.value === chosen));

  useEffect(() => {
    if (!open) return;
    const outside = (e: PointerEvent) => { if (!root.current!.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("pointerdown", outside);
    return () => document.removeEventListener("pointerdown", outside);
  }, [open]);
  useEffect(() => { if (open) list.current?.children[active]?.scrollIntoView?.({ block: "nearest" }); }, [open, active]);

  const show = () => { setActive(current); setOpen(true); };
  const pick = (i: number) => {
    setOpen(false);
    if (onChange) onChange(options[i].value); else setOwn(options[i].value);
  };
  const keys = (e: KeyboardEvent) => {
    const last = options.length - 1;
    const to = { ArrowDown: active + 1, ArrowUp: active - 1, Home: 0, End: last, PageDown: active + 10, PageUp: active - 10 }[e.key];
    if (to !== undefined) {
      e.preventDefault();
      if (open) setActive(Math.min(last, Math.max(0, to))); else show();
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (open) pick(active); else show();
    } else if (e.key === "Escape" && open) {
      e.preventDefault();
      e.stopPropagation();
      setOpen(false);
    } else if (e.key === "Tab" && open) {
      pick(active);
    } else if (e.key.length === 1 && !e.ctrlKey && !e.metaKey) {
      const now = Date.now();
      typed.current = { text: (now - typed.current.at < 700 ? typed.current.text : "") + e.key.toLowerCase(), at: now };
      const hit = options.findIndex((o) => o.label.toLowerCase().startsWith(typed.current.text));
      if (hit >= 0) { if (!open) show(); setActive(hit); }
    }
  };
  const shown = options[current];
  return (
    <div className={`field ${inline ? "inline" : ""}`} ref={root}>
      <span id={`${id}l`}>{label}</span>
      <div className="select">
        <button type="button" role="combobox" aria-haspopup="listbox" aria-expanded={open} aria-controls={`${id}o`}
          aria-labelledby={`${id}l ${id}v`} aria-activedescendant={open ? `${id}-${active}` : undefined}
          onClick={() => (open ? setOpen(false) : show())} onKeyDown={keys}>
          <span id={`${id}v`}>{shown?.mark && <i className={`dot ${shown.mark}`} />}{shown?.label ?? "Choose"}</span>
          <svg viewBox="0 0 12 12" aria-hidden="true"><path d="m2.5 4.5 3.5 3.5 3.5-3.5" /></svg>
        </button>
        {open && (
          <ul id={`${id}o`} role="listbox" aria-labelledby={`${id}l`} ref={list}>
            {options.map((o, i) => (
              <li key={o.value} id={`${id}-${i}`} role="option" aria-selected={i === current}
                className={i === active ? "active" : ""} onPointerMove={() => setActive(i)} onClick={() => pick(i)}>
                {o.mark && <i className={`dot ${o.mark}`} />}<span>{o.label}</span>{o.note && <small>{o.note}</small>}
              </li>
            ))}
          </ul>
        )}
      </div>
      {name && <input type="hidden" name={name} value={chosen} />}
    </div>
  );
}
