// Browser/Node port of the trained scikit-learn pipeline (TF-IDF + Logistic Regression).
// Mirrors src/preprocess.py clean_text() and TfidfVectorizer(ngram_range=(1,2), stop_words="english",
// sublinear_tf=True, norm="l2"). MODEL = {terms: {term: [idf, weight]}, intercept, stop: [...]}
// Positive weight = pushes towards FAKE.
function makePredictor(MODEL) {
  const stop = new Set(MODEL.stop);

  function cleanText(text) {
    return String(text).toLowerCase()
      .replace(/https?:\/\/\S+|www\.\S+/g, " ")
      .replace(/[^a-z0-9!\s]/g, " ")
      .replace(/\s+/g, " ").trim();
  }

  function features(cleaned) {
    const tokens = (cleaned.match(/\b\w\w+\b/g) || []).filter(t => !stop.has(t));
    const counts = new Map();
    const add = t => counts.set(t, (counts.get(t) || 0) + 1);
    tokens.forEach(add);
    for (let i = 0; i + 1 < tokens.length; i++) add(tokens[i] + " " + tokens[i + 1]);
    const vec = [];
    let norm = 0;
    for (const [term, c] of counts) {
      const entry = MODEL.terms[term];
      if (!entry) continue;
      const v = (1 + Math.log(c)) * entry[0];
      vec.push([term, v, entry[1]]);
      norm += v * v;
    }
    norm = Math.sqrt(norm) || 1;
    return vec.map(([term, v, w]) => [term, v / norm, w]);
  }

  return function predict(text, topN = 6) {
    const cleaned = cleanText(text);
    if (!cleaned) throw new Error("Please enter some text");
    const feats = features(cleaned);
    let z = MODEL.intercept;
    const contrib = feats.map(([term, v, w]) => { z += v * w; return { word: term, weight: v * w }; });
    const fakeP = 1 / (1 + Math.exp(-z));
    const reasons = contrib.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)).slice(0, topN)
      .map(r => ({ word: r.word, direction: r.weight > 0 ? "FAKE" : "REAL", weight: r.weight }));
    return { label: fakeP >= 0.5 ? "FAKE" : "REAL", fake_probability: fakeP,
             confidence: Math.max(fakeP, 1 - fakeP), reasons, known_words: feats.length };
  };
}
if (typeof module !== "undefined") module.exports = { makePredictor };
