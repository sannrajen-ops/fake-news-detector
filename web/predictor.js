/*
 * predictor.js - The trained model, running in a web browser
 * ==========================================================
 *
 * This is a JavaScript copy of the Python prediction pipeline, so the live demo
 * (docs/index.html) works in any browser with no server and no installation.
 *
 * It repeats exactly what Python does:
 *   1. clean_text()        - same cleaning as src/preprocess.py
 *   2. TF-IDF features     - same settings as TfidfVectorizer in src/train.py
 *                            (words + 2-word phrases, English stop words removed,
 *                             1 + log(count), scaled to unit length)
 *   3. Logistic Regression - weighted sum of the features -> probability
 *
 * The numbers (the "learned knowledge") come from web/model.json, which
 * web/build.py exports from the trained Python model:
 *   MODEL.terms[word]  = [idf, weight]   (positive weight = pushes towards FAKE)
 *   MODEL.intercept    = the starting score before any words are counted
 *   MODEL.stop         = the English stop-word list ("the", "is", "and", ...)
 *
 * Tested: matches the Python model's labels on 303/303 test texts.
 */
// ====================================================================
// FUNCTION: makePredictor(MODEL)
// --------------------------------------------------------------------
// Sets up the model in the browser and returns a ready-to-use predict() function.
// Input : MODEL -> the learned numbers loaded from web/model.json
// Output: predict(text) -> checks one piece of news text
// ====================================================================
function makePredictor(MODEL) {
  const stop = new Set(MODEL.stop);   // a Set makes "is this a stop word?" checks fast

  // ====================================================================
  // FUNCTION: cleanText(text)                       (Step 1)
  // ------------------------------------------------------------------
  // Cleans text exactly like clean_text() in src/preprocess.py:
  // lowercase, remove links, remove punctuation (keep "!"), tidy spaces.
  // Input : raw text      Output: cleaned text
  // ====================================================================
  function cleanText(text) {
    return String(text).toLowerCase()                 // lowercase
      .replace(/https?:\/\/\S+|www\.\S+/g, " ")       // remove web links
      .replace(/[^a-z0-9!\s]/g, " ")                  // remove punctuation, keep "!"
      .replace(/\s+/g, " ").trim();                   // tidy spaces
  }

  // ====================================================================
  // FUNCTION: features(cleaned)                     (Step 2)
  // ------------------------------------------------------------------
  // Turns cleaned text into TF-IDF numbers, like TfidfVectorizer in train.py:
  //   - split into words, drop stop words ("the", "is", ...)
  //   - count single words AND two-word phrases ("secret plan")
  //   - score each known word = (1 + log(count)) x idf
  //   - scale all scores so the text has length 1 (L2 normalisation)
  // Input : cleaned text
  // Output: list of [word, score, learned weight] for words the model knows
  // ====================================================================
  function features(cleaned) {
    // Split into words of 2+ letters (same rule as scikit-learn) and drop stop words
    const tokens = (cleaned.match(/\b\w\w+\b/g) || []).filter(t => !stop.has(t));

    // Count every single word AND every pair of neighbouring words ("secret plan")
    const counts = new Map();
    const add = t => counts.set(t, (counts.get(t) || 0) + 1);
    tokens.forEach(add);
    for (let i = 0; i + 1 < tokens.length; i++) add(tokens[i] + " " + tokens[i + 1]);

    // Keep only words the model learned; score = (1 + log(count)) x idf
    const vec = [];
    let norm = 0;
    for (const [term, c] of counts) {
      const entry = MODEL.terms[term];
      if (!entry) continue;                 // unknown word: the model has no opinion on it
      const v = (1 + Math.log(c)) * entry[0];
      vec.push([term, v, entry[1]]);
      norm += v * v;
    }

    // Scale to unit length (L2 norm), so long and short texts are comparable
    norm = Math.sqrt(norm) || 1;
    return vec.map(([term, v, w]) => [term, v / norm, w]);
  }

  // ====================================================================
  // FUNCTION: predict(text, topN)                   (Step 3)
  // ------------------------------------------------------------------
  // Runs Logistic Regression to give the final verdict:
  //   score       = intercept + sum(word score x learned weight)
  //   probability = sigmoid(score) = 1 / (1 + e^-score)   -> between 0 and 1
  //   label       = FAKE if probability >= 0.5, otherwise REAL
  // Input : text -> any news text; topN -> how many reason words to return
  // Output: { label, fake_probability, confidence, reasons, known_words }
  // ====================================================================
  return function predict(text, topN = 6) {
    const cleaned = cleanText(text);
    if (!cleaned) throw new Error("Please enter some text");
    const feats = features(cleaned);

    // Score = intercept + sum of (feature value x learned weight)
    let z = MODEL.intercept;
    const contrib = feats.map(([term, v, w]) => { z += v * w; return { word: term, weight: v * w }; });

    // The sigmoid squashes any score into a probability between 0 and 1
    const fakeP = 1 / (1 + Math.exp(-z));

    // Reasons = the words with the biggest influence (positive = FAKE, negative = REAL)
    const reasons = contrib.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)).slice(0, topN)
      .map(r => ({ word: r.word, direction: r.weight > 0 ? "FAKE" : "REAL", weight: r.weight }));

    return { label: fakeP >= 0.5 ? "FAKE" : "REAL", fake_probability: fakeP,
             confidence: Math.max(fakeP, 1 - fakeP), reasons,
             known_words: feats.length };   // few known words = less reliable result
  };
}

// Allow Node.js (used for testing) to import this file as well as the browser
if (typeof module !== "undefined") module.exports = { makePredictor };
