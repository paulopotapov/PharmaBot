import { createContext, useContext } from "react";
import type { DataSource, Fleet, Spec } from "./data/types";

export interface App {
  source: DataSource; spec: Spec; fleet: Fleet; connected: boolean;
  robot: string; component: string | null;
  open: (page: string, robot?: string, component?: string | null) => void;
  /** Runs an operator action, asking for the password first when needed. */
  act: (run: () => Promise<void>, done: string) => Promise<void>;
}
export const AppContext = createContext<App | null>(null);
export const useApp = () => useContext(AppContext)!;
