import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { MyDataPage } from "./MyDataPage";
import { applyTheme, storedTheme } from "./theme";
import "./styles.css";

applyTheme(storedTheme()); // before the first paint
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <MyDataPage />
  </StrictMode>,
);
