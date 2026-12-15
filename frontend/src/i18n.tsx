import { createContext, useContext, useLayoutEffect, useState, type ReactNode } from "react";

type Language = "zh" | "en";
type Theme = "light" | "dark";

interface Preferences {
  language: Language;
  locale: string;
  theme: Theme;
  t: (zh: string, en: string) => string;
  setLanguage: (language: Language) => void;
  setTheme: (theme: Theme) => void;
}

const Locale = createContext<Preferences | null>(null);

function stored(key: string) {
  try { return localStorage.getItem(key); } catch { return null; }
}

export function PreferencesProvider({ children }: { children: ReactNode }) {
  const [language, setLanguage] = useState<Language>(() => stored("modelcaliper.language") === "en" ? "en" : "zh");
  const [theme, setTheme] = useState<Theme>(() => {
    const saved = stored("modelcaliper.theme");
    if (saved === "dark" || saved === "light") return saved;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  });
  const locale = language === "zh" ? "zh-CN" : "en";

  useLayoutEffect(() => {
    document.documentElement.lang = locale;
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("modelcaliper.language", language);
      localStorage.setItem("modelcaliper.theme", theme);
    } catch { /* The active preferences still apply when browser storage is unavailable. */ }
  }, [locale, language, theme]);

  return <Locale.Provider value={{ language, locale, theme, t: (zh, en) => language === "zh" ? zh : en,
    setLanguage, setTheme }}>{children}</Locale.Provider>;
}

export function useLocale() {
  const preferences = useContext(Locale);
  if (!preferences) throw new Error("PreferencesProvider is required.");
  return preferences;
}

export function PreferencesControls() {
  const { t, language, theme, setLanguage, setTheme } = useLocale();
  return <div className="preferences">
    <div className="preferences-control" role="group" aria-label={t("语言", "Language")}>
      <button type="button" lang="zh-CN" aria-pressed={language === "zh"} onClick={() => setLanguage("zh")}>中文</button>
      <button type="button" lang="en" aria-pressed={language === "en"} onClick={() => setLanguage("en")}>EN</button>
    </div>
    <div className="preferences-control" role="group" aria-label={t("显示主题", "Color theme")}>
      <button type="button" title={t("浅色", "Light")} aria-label={t("浅色", "Light")} aria-pressed={theme === "light"}
        onClick={() => setTheme("light")}><span className="theme-sun" aria-hidden="true">☀</span></button>
      <button type="button" title={t("深色", "Dark")} aria-label={t("深色", "Dark")} aria-pressed={theme === "dark"}
        onClick={() => setTheme("dark")}><span className="theme-moon" aria-hidden="true">☾</span></button>
    </div>
  </div>;
}
