import { useState } from "react";
import type { DatasetOption } from "./api";
import { useLocale } from "./i18n";

export const datasetKey = (row: Pick<DatasetOption, "id" | "revision">) => JSON.stringify([row.id, row.revision]);
export const datasetLabel = (value: string) => value.replace(/^evalscope-/, "");
export const datasetCategory = (row: DatasetOption) => row.category ?? "本地题库";
export function datasetSource(row: { source_hub?: string | null; source?: string | null }, language = "zh"): string {
  if (row.source_hub === "modelscope" || row.source?.includes("modelscope.cn/")) return "ModelScope";
  if (row.source_hub === "huggingface" || row.source?.includes("huggingface.co/")) return "Hugging Face";
  return language === "en" ? "Local" : "本地";
}

const categoryNames: Record<string, string> = {
  本地题库: "Local datasets", 视觉与多模态: "Vision & multimodal", 阅读理解: "Reading comprehension",
  智能体与工具: "Agents & tools", 数学推理: "Math & reasoning", 指令遵循: "Instruction following",
  语言任务: "Language tasks", 通用语言: "General language", 科学与常识: "Science & commonsense",
  逻辑推理: "Logical reasoning", 综合知识: "General knowledge", 代码与工具: "Code & tools",
  医学: "Medicine", 内容生成: "Content generation", 安全与可靠性: "Safety & reliability",
};
export const categoryLabel = (name: string, language: string) => language === "en" ? categoryNames[name] ?? name : name;

export function useDatasetFilters(datasets: DatasetOption[]) {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("");
  const categories = [...new Set(datasets.map(datasetCategory))];
  const terms = query.toLocaleLowerCase().trim().split(/\s+/).filter(Boolean);
  const matches = datasets.filter((row) => {
    const categoryKey = datasetCategory(row);
    const text = [row.title, row.id, row.benchmark, categoryKey, categoryLabel(categoryKey, "en"), datasetSource(row),
      ...(row.tags ?? []), ...(row.overview?.metrics ?? []), row.overview?.primary_metric, row.overview?.modality]
      .join(" ").toLocaleLowerCase();
    return (!category || category === categoryKey) && terms.every((term) => text.includes(term));
  });
  return { query, category, categories, matches, setQuery, setCategory };
}

export function DatasetFilters({ filters, onChange }: {
  filters: ReturnType<typeof useDatasetFilters>;
  onChange?: () => void;
}) {
  const { t, language } = useLocale();
  return <>
    <label className="field"><span>{t("搜索题库", "Search benchmarks")}</span>
      <input type="search" value={filters.query} placeholder={t("名称、标识、标签或指标", "Name, ID, tag or metric")}
        onKeyDown={(event) => { if (event.key === "Enter") event.preventDefault(); }}
        onChange={(event) => { filters.setQuery(event.target.value); onChange?.(); }} />
    </label>
    <label className="field"><span>{t("题库类别", "Category")}</span>
      <select value={filters.category} onChange={(event) => { filters.setCategory(event.target.value); onChange?.(); }}>
        <option value="">{t("全部类别", "All categories")}</option>
        {filters.categories.map((name) => <option key={name} value={name}>{categoryLabel(name, language)}</option>)}
      </select>
    </label>
  </>;
}
