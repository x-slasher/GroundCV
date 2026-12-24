import { useEffect, useState, type ReactNode } from "react";
import { applyTheme, KEY, saveTheme, storedTheme, systemTheme, type Theme } from "../theme";

function Logo() {
  return (
    <svg className="logo" viewBox="0 0 32 32" width="34" height="34" aria-hidden="true">
      <path className="art-paper" d="M7 3h12l7 7v19H7z" />
      <path className="art-fold" d="M19 3l7 7h-7z" />
      <path className="art-line" d="M11 14h11M11 24h7" />
      <path className="art-mark" d="M10 19h13" />
    </svg>
  );
}

/** The header of both pages: name, the page's own buttons and the theme switch. */
export function TopBar({ children }: { children?: ReactNode }) {
  const [theme, setTheme] = useState<Theme>(() => storedTheme() ?? systemTheme());

  useEffect(() => {
    applyTheme(storedTheme());
    const onStorage = (e: StorageEvent) => {
      if (e.key !== KEY) return; // the other tab changed the theme
      applyTheme(storedTheme());
      setTheme(storedTheme() ?? systemTheme());
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  const toggle = () => {
    const next: Theme = theme === "dark" ? "light" : "dark";
    saveTheme(next);
    setTheme(next);
  };

  return (
    <header className="topbar">
      <div className="topbar-inner">
        <div className="brand">
          <Logo />
          <div>
            <h1>GroundCV</h1>
            <p>Everything stays on this computer.</p>
          </div>
        </div>
        <div className="topbar-actions">
          {children}
          <button
            type="button"
            className="theme-toggle"
            onClick={toggle}
            aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
          >
            <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
              {theme === "dark" ? (
                <>
                  <circle cx="12" cy="12" r="4.5" />
                  <path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M5 5l1.7 1.7M17.3 17.3L19 19M5 19l1.7-1.7M17.3 6.7L19 5" />
                </>
              ) : (
                <path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z" />
              )}
            </svg>
          </button>
        </div>
      </div>
    </header>
  );
}
