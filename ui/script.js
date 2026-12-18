// Extracted from pastemedia/Manipuri-AI ui/app.js
// Offline bidirectional Meitei Mayek <-> Bengali + Phonetic Latin -> Mayek converter
const zipMap = (a, b) => {
    const ka = [...a], kb = [...b], m = {};
    for (let i = 0; i < ka.length; i++) m[ka[i]] = kb[i];
    return m;
};
const M_BASE = zipMap("ꯀꯁꯂꯃꯄꯅꯆꯇꯈꯉꯊꯋꯌꯍꯎꯏꯐꯑꯒꯓꯔꯕꯖꯗꯘꯙꯚ", "কসলমপনচতখঙথৱযহউইফঅগঝরবজদঘধভ");
const M_FINAL = zipMap("ꯛꯜꯝꯞꯟꯠꯡꯢ", "কলমপনতংই");
const M_SIGNS = zipMap("ꯣꯤꯥꯦꯧꯨꯩꯪ", "োিােৌুৈং");
const M_ATIYA = {"ꯥ":"আ","ꯦ":"এ","ꯩ":"ঐ","ꯣ":"ও","ꯧ":"ঔ"};
const M_CLUST = {"ꯛ":"ꯀ","ꯜ":"ꯂ","ꯝ":"ꯄꯐꯕꯚꯃ","ꯞ":"ꯄ","ꯟ":"ꯇꯊꯗꯙꯅ","ꯠ":"ꯇ"};
const M_PUNCT = zipMap("꯰꯱꯲꯳꯴꯵꯶꯷꯸꯹꯫꯬", "০১২৩৪৫৬৭৮৯।॥");
const B_BASE = zipMap("কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহৰৱ", "ꯀꯈꯒꯘꯉꯆꯆꯖꯓꯅꯇꯊꯗꯙꯅꯇꯊꯗꯙꯅꯄꯐꯕꯚꯃꯌꯔꯂꯁꯁꯁꯍꯔꯋ");
const B_FINAL = zipMap("কলমপনতটঙ", "ꯛꯜꯝꯞꯟꯠꯠꯡ");
const B_FVALS = new Set(Object.values(B_FINAL));
const B_SIGNS = Object.assign(zipMap("ািীুূেৈোৌ", "ꯥꯤꯤꯨꯨꯦꯩꯣꯧ"), {"ৃ":"꯭ꯔꯤ"});
const B_OTHER = Object.assign(zipMap("অইঈউঊৎং", "ꯑꯏꯏꯎꯎꯠꯡ"), {"আ":"ꯑꯥ","এ":"ꯑꯦ","ঐ":"ꯑꯩ","ও":"ꯑꯣ","ঔ":"ꯑꯧ","ঋ":"ꯔꯤ"});
const B_SUFF = new Set(["বা","পা","দা","গী","কি","না","গি","খি","লখি","লে","লি","কনি"]);
const B_PUNCT = zipMap("০১২৩৪৫৬৭৮৯।॥", "꯰꯱꯲꯳꯴꯵꯶꯷꯸꯹꯫꯬");
const B_LEX = {"ডাঃ":"ꯗꯥ.","অমগী":"ꯑꯃꯒꯤ","অমনা":"ꯑꯃꯅꯥ","অমদা":"ꯑꯃꯗꯥ","অমনি":"ꯑꯃꯅꯤ","মনিপুরগী":"ꯃꯅꯤꯄꯨꯔꯒꯤ","ঐ":"ꯑꯩ","সিস্তেম":"ꯁꯤꯁ꯭ꯇꯦꯝ","মৈতৈলোন":"ꯃꯩꯇꯩꯂꯣꯟ","মণিপুর":"ꯃꯅꯤꯄꯨꯔ","মনিপুর":"ꯃꯅꯤꯄꯨꯔ","হায়খি":"ꯍꯥꯏꯈꯤ","খংবা":"ꯈꯪꯕꯥ","নং":"ꯅꯪ","ফীদবেক":"ꯐꯤꯗꯕꯦꯛ"};
const M_LEX = {"ꯑꯩ":"ঐ","ꯃꯅꯤꯄꯨꯔ":"মণিপুর","ꯃꯅꯤꯄꯨꯔꯒꯤ":"মনিপুরগী","ꯃꯩꯇꯩꯂꯣꯟ":"মৈতৈলোন","ꯅꯪ":"নং"};

function mayekToBengali(text) {
    const s = text.replace(/[꯰-꯹꯫꯬]/g, ch => M_PUNCT[ch] || ch);
    return s.replace(/[ꯀ-ꯪ꯭]+/g, word => {
        if (M_LEX[word]) return M_LEX[word];
        let out = "", i = 0;
        while (i < word.length) {
            const c = word[i], nxt = word[i + 1] || "";
            if (c === "ꯑ" && M_ATIYA[nxt]) { out += M_ATIYA[nxt]; i += 2; continue; }
            if (M_BASE[c]) out += M_BASE[c];
            else if (M_FINAL[c]) {
                if (c === "ꯠ" && !nxt) out += "ৎ";
                else if (nxt && M_CLUST[c] && M_CLUST[c].includes(nxt)) out += M_FINAL[c] + "্";
                else out += M_FINAL[c];
            } else if (M_SIGNS[c]) out += M_SIGNS[c];
            else if (c === "꯭") out += "্";
            else out += c;
            i++;
        }
        return out;
    });
}

function bengaliToMayek(text) {
    const s = text.normalize("NFC").replace(/[০-৯।॥]/g, ch => B_PUNCT[ch] || ch);
    return s.replace(/[ঀ-ৣৰৱঃ]+/g, raw => {
        if (B_LEX[raw]) return B_LEX[raw];
        const w = raw.replace(/য়/g, "য").replace(/ড়/g, "র").replace(/ঢ়/g, "র");
        const out = [];
        for (let i = 0; i < w.length; i++) {
            const c = w[i], after = w.slice(i + 1);
            if (B_BASE[c]) {
                if (B_FINAL[c] && i > 0 && (!after || after.startsWith("্"))) out.push(B_FINAL[c]);
                else if (B_FINAL[c] && i > 0 && w[i - 1] !== "্" && B_SUFF.has(after)) out.push(B_FINAL[c]);
                else out.push(B_BASE[c]);
            } else if (c === "্" && i > 0 && B_BASE[w[i - 1]]) {
                if (!B_FVALS.has(out[out.length - 1])) out.push("꯭");
            } else if (B_SIGNS[c] && i > 0 && B_BASE[w[i - 1]]) out.push(B_SIGNS[c]);
            else if (B_OTHER[c]) out.push(B_OTHER[c]);
            else out.push(c);
        }
        return out.join("");
    });
}

// Phonetic Latin -> Meitei Mayek (meiteilon/meitei-mayek v0.2.0 compatible)
const L_CONS = [
    ["kh","ꯈ"],["ng","ꯉ"],["th","ꯊ"],["ph","ꯐ"],["gh","ꯘ"],["dh","ꯙ"],["bh","ꯚ"],["jh","ꯓ"],["ch","ꯆ"],["sh","ꯁ"],
    ["k","ꯀ"],["s","ꯁ"],["l","ꯂ"],["m","ꯃ"],["p","ꯄ"],["n","ꯅ"],["c","ꯆ"],["t","ꯇ"],["w","ꯋ"],["y","ꯌ"],["h","ꯍ"],
    ["f","ꯐ"],["g","ꯒ"],["r","ꯔ"],["b","ꯕ"],["j","ꯖ"],["d","ꯗ"],["v","ꯚ"],["z","ꯖ"]
];
const L_LONSUM = {"ꯀ":"ꯛ","ꯂ":"ꯜ","ꯃ":"ꯝ","ꯄ":"ꯞ","ꯅ":"ꯟ","ꯇ":"ꯠ","ꯉ":"ꯡ","ꯏ":"ꯢ"};
const L_VOW = [
    ["aa","ꯥ",true],["ee","ꯤ",false],["oo","ꯨ",false],["ai","ꯩ",false],["ei","ꯩ",false],["oi","ꯣꯏ",false],["ou","ꯧ",false],["au","ꯧ",false],
    ["a","",true],["i","ꯤ",false],["u","ꯨ",false],["e","ꯦ",false],["o","ꯣ",false]
];
const L_DIG = zipMap("0123456789", "꯰꯱꯲꯳꯴꯵꯶꯷꯸꯹");
function latinWordToMayek(word) {
    const w = word.toLowerCase();
    let out = "", i = 0, prevCons = null;
    const flushCoda = () => {
        if (prevCons) {
            out += L_LONSUM[prevCons] || prevCons;
            prevCons = null;
        }
    };
    while (i < w.length) {
        if (L_DIG[w[i]]) { flushCoda(); out += L_DIG[w[i++]]; continue; }
        let matchedV = null;
        for (const v of L_VOW) {
            if (w.startsWith(v[0], i)) { matchedV = v; break; }
        }
        if (matchedV) {
            const [pat, sign, isA] = matchedV;
            if (prevCons) {
                out += prevCons + sign;
                prevCons = null;
            } else {
                if (pat === "i" || pat === "ee") out += "ꯏ";
                else if (pat === "u" || pat === "oo") out += "ꯎ";
                else if (pat === "oi") out += "ꯑꯣꯏ";
                else out += "ꯑ" + sign;
            }
            i += pat.length;
            continue;
        }
        let matchedC = null;
        for (const c of L_CONS) {
            if (w.startsWith(c[0], i)) { matchedC = c; break; }
        }
        if (matchedC) {
            if (prevCons) {
                if (L_LONSUM[prevCons]) out += L_LONSUM[prevCons];
                else out += prevCons + "꯭";
            }
            prevCons = matchedC[1];
            i += matchedC[0].length;
            continue;
        }
        flushCoda();
        out += w[i++];
    }
    flushCoda();
    return out;
}
function latinToMayek(text) {
    return text.replace(/[A-Za-z0-9]+/g, w => latinWordToMayek(w)).replace(/\./g, "꯫");
}
