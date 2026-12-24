import { createContext, useContext } from "react";

export const SettingsDialogContext = createContext<{ open: () => void }>({ open: () => {} });

export function useSettingsDialog() {
  return useContext(SettingsDialogContext);
}
