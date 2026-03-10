"use client";

import ProbabilityBar from "./ProbabilityBar";

/**
 * ResultCard
 * Displays the prediction result returned from the API.
 */
export default function ResultCard({ result }) {
  if (!result) return null;

  const isAI = result.prediction === "AI Generated";
  const accent = isAI ? "#d4452a" : "#2a7d4f";
  const bgTint = isAI ? "#fff5f3" : "#f2faf6";
  const badge  = isAI ? "AI Generated" : "Human Written";

  return (
    <div
      className="rounded-xl border p-6 space-y-5"
      style={{ backgroundColor: bgTint, borderColor: isAI ? "#f8d0c8" : "#b8e0cc" }}
    >
      {/* Header */}
      <div className="flex items-center justify-between">
        <span className="text-xs font-mono uppercase tracking-widest text-gray-400">
          Result
        </span>
        <span
          className="text-xs font-mono font-semibold px-3 py-1 rounded-full"
          style={{ backgroundColor: accent, color: "#fff" }}
        >
          {badge}
        </span>
      </div>

      {/* Probabilities */}
      <div className="space-y-3">
        <ProbabilityBar label="AI Generated"   value={result.ai_probability}    color="#d4452a" />
        <ProbabilityBar label="Human Written"  value={result.human_probability} color="#2a7d4f" />
      </div>

      {/* Confidence */}
      <div className="flex items-center gap-2 pt-1 border-t border-gray-200">
        <span className="text-xs text-gray-400">Model confidence:</span>
        <span className="text-xs font-mono font-medium" style={{ color: accent }}>
          {result.confidence}
        </span>
      </div>

      {/* Explanation */}
      <div className="text-xs text-gray-500 leading-relaxed bg-white rounded-lg p-3 border border-gray-100">
        <span className="font-semibold text-gray-700">How it works: </span>
        The model uses TF-IDF to extract word frequency features, then a Logistic Regression
        classifier trained on the HC3 dataset (human vs ChatGPT answers) estimates the
        probability of each class.
      </div>
    </div>
  );
}
