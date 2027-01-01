// The item map of streamRows8_4x4K (item k of this CTA -> query tile, rows, head) and an item's key-tile mask: two lambdas, included by the
// consumer and by the two list kernels below it (itemTable8K, itemPlan8K), so that the three can never disagree.
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    if constexpr (LIST) {   // (the planner's list: first query mask word of the item | query tiles << 16; 0 = done)
      if (k >= 64) return false;
      const uint32_t d = jobs[k];
      if (!d) return false;
      const uint32_t w = (d & 0xffffu) - 16u;
      h = (w >> 5) & 3u; row0 = (w >> 5) & ~3u; q0 = (w & 31u) * BQ;
      isPair = (d >> 16) == 2u || (!P8T && (d >> 16) == 3u);
      return true;
    }
    const int c = (int)blockIdx.x;
    if constexpr (EXP_FMA == 28) {
      // DANIAL (@Danialgharaie): 19 query tiles per four rows = four quads and a triple (grid coprime to 5, R2UR=2).
#if LF_FL_SP_DYN
      if constexpr (DYN_T) {
        if (dynOn) {
          if ((unsigned)dynItem >= (unsigned)p.items) return false;
          const int g = (int)((unsigned)dynItem / 5u);
          const int qi = dynItem - 5 * g;
          const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
          h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
          isPair = qi == 4;
          q0 = qi * 4 * BQ;
          return true;
        }
      }
#endif
      const int raw = k * G + c;
      if (raw >= p.items) return false;
      int g, qi;
      if (k < p.tailP) {
        g = (int)((unsigned)raw / 5u);
        qi = raw - 5 * g;
      } else {
        const int j = k - p.tailP, x = j * G + c;
        const int u = j * p.tailE + min(c, p.tailE), v = x - u;
        const int quads = min(u, p.tailHA) + min(v, p.tailHB);
        const bool full = c < p.tailE ? u < p.tailHA : v < p.tailHB;
        g = (int)((unsigned)p.tailP / 5u) * G + (full ? quads >> 2 : x - quads);
        qi = full ? (quads & 3) : 4;
      }
      const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
      h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
      isPair = qi == 4;
      q0 = qi * 4 * BQ;
      return true;
    }
    if constexpr (P8T) {
      const int qF = qt1 / 4, nQ = 2 * (qF - 1), per = nQ + 3;
      int grp, kd;
#if LF_FL_SP_DYN
      if (DYN_T && dynOn) {
        if ((unsigned)dynItem >= (unsigned)p.items) return false;
        grp = (int)__umulhi((uint32_t)dynItem + 1u, p.invQ); kd = dynItem - per * grp;
      } else
#endif
      if (p.tailHA == 0) {
        int item;
        if (k < p.fullWaves) {
          const int rm = (int)p.rotMode;
          const uint32_t t = (uint32_t)(c + k * rm);
          const int b = (rm == 0) ? c : (int)(t - __umulhi(t + 1u, p.invG) * (uint32_t)G);
          item = b + k * G;
        } else { item = c + k * G; if (item >= p.items) return false; }
        grp = (int)__umulhi((uint32_t)item + 1u, p.invQ); kd = item - per * grp;
      }
      else if (k < p.tailP) { const int item = k * G + c; grp = (int)((unsigned)item / 7u); kd = item - 7 * grp; }
      else {
        const int a = p.tailHA, d = p.tailHB, tc = G - a - d, r = k - p.tailP;
        const int cls = c < a ? 0 : (c < a + d ? 1 : 2);
        const int nb = cls == 0 ? 6 : (cls == 1 ? 5 : 3), nt = cls == 0 ? 1 : (cls == 1 ? 2 : 5);
        if (r >= nb + nt) return false;
        if (r < nb) { const int j = (r < 3) ? r * G + c : 3 * G + (r - 3) * (a + d) + c; const int q5 = (int)((unsigned)j / 5u); grp = p.tailG0 + q5; kd = j - 5 * q5; }
        else {
          const int q = r - nb, j = (q == 0) ? c : (q == 1 ? G + c - a : G + d + tc + (q - 2) * tc + c - a - d);
          grp = p.tailG0 + (j >> 1); kd = 5 + (j & 1);
        }
      }
      const int rg8 = (p.rows + 7) / 8;
      int g8;
      if (!ROW_HEADS || (heads == 4 && qOrdK)) {
        if (heads == 4) {
          const int hi = (grp >= 2 * rg8), r = grp - hi * (2 * rg8), lo = (r >= rg8);
          h = 2 * hi + lo; g8 = r - lo * rg8;
        } else { h = (int)__umulhi((uint32_t)grp + 1u, p.invRg); g8 = grp - h * rg8; }
      } else if (heads == 4) { g8 = grp >> 2; h = grp & 3; }
      else { g8 = (int)__umulhi((uint32_t)grp + 1u, p.invH); h = grp - g8 * heads; }
      isPair = (kd == nQ);
      if (kd < nQ) { const int hf = (kd >= qF - 1) ? 1 : 0; row0 = g8 * 8 + hf * 4; q0 = (kd - hf * (qF - 1)) * 4 * BQ; }
      else if (kd == nQ) { row0 = g8 * 8; q0 = 2 * nQ * BQ; }
      else { row0 = g8 * 8 + (kd - nQ - 1) * 4; q0 = triQ0; }
      return true;
    }
    if constexpr (P8) {
      const int p8FullQ = qt1 / 4, p8PerG8 = 2 * p8FullQ + 1, p8Rg8 = (p.rows + 7) / 8;
      int item;
#if LF_FL_SP_DYN
      if (DYN_T && dynOn) {
        item = dynItem;
        if ((unsigned)item >= (unsigned)p.items) return false;
      } else
#endif
      if (k < p.fullWaves) {
        const int rm = (int)p.rotMode;
        const uint32_t t = (uint32_t)(c + k * rm);
        const int b = (rm == 0) ? c : (int)(t - __umulhi(t + 1u, p.invG) * (uint32_t)G);
        item = b + k * G;
      } else {
        item = c + k * G;
        if (item >= p.items) return false;
      }
      const uint32_t grp = __umulhi((uint32_t)item + 1u, p.invQ);
      const int qi = item - (int)grp * p8PerG8;
      int g8;
      if constexpr (ROW_HEADS) {
        if (heads == 4 && qOrdK) {
          const int g = (int)grp;
          const int hi = (g >= 2 * p8Rg8), r = g - hi * (2 * p8Rg8), lo = (r >= p8Rg8);
          h = 2 * hi + lo; g8 = r - lo * p8Rg8;
        } else if (heads == 4) {
          g8 = (int)(grp >> 2); h = (int)(grp & 3u);
        } else {
          g8 = (int)__umulhi(grp + 1u, p.invH); h = (int)grp - g8 * heads;
        }
      } else {
        if (heads == 4) {
          const int g = (int)grp;
          const int hi = (g >= 2 * p8Rg8), r = g - hi * (2 * p8Rg8), lo = (r >= p8Rg8);
          h = 2 * hi + lo; g8 = r - lo * p8Rg8;
        } else {
          h = (int)__umulhi(grp + 1u, p.invRg); g8 = (int)grp - h * p8Rg8;
        }
      }
      if (qi < p8FullQ) { isPair = false; row0 = g8 * 8; q0 = qi * 4 * BQ; }
      else if (qi < 2 * p8FullQ) { isPair = false; row0 = g8 * 8 + 4; q0 = (qi - p8FullQ) * 4 * BQ; }
      else { isPair = true; row0 = g8 * 8; q0 = p8FullQ * 4 * BQ; }
      return true;
    }
    if constexpr (SPLIT) {
#if LF_FL_SP_DYN
      if constexpr (DYN_T) {
        if (dynOn) {
          if (!split16ItemDyn(p, dynItem, heads, q0, row0, h, isPair)) return false;
          if (heads == 4 && qOrdK) {
            const int g = row0 + h;
            const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
            h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
          }
          return true;
        }
      }
#endif
      if (!split16Item(p, k, c, G, heads, q0, row0, h, isPair)) return false;
      if (heads == 4 && qOrdK) {
        const int g = row0 + h;
        const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
        h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
      }
      if constexpr (SPARSE) {
        // (#1256, ChatGPT's deal + fable's test: G is a multiple of 4, so every CTA kept ONE query quarter for all its full quartets; with
        //  sparse masks the quarters cost unequal work. Rotate the full quartets by their row group; lone quads and triples keep their
        //  place. Same items, same bytes, other owners)
        if (!isPair && (k < p.tailP || (k == p.tailP && c < p.tailE)) && (k * G + c) < p.tailHA)
          q0 = (((q0 / (4 * BQ)) - (row0 >> 2)) & 3) * (4 * BQ);
      }
      return true;
    }
    uint32_t grp;
    int qi;
#if LF_FL_SP_DYN
    if (DYN_T && dynOn) {
      if ((unsigned)dynItem >= (unsigned)p.items) return false;
      grp = __umulhi((uint32_t)dynItem + 1u, p.invQ);
      qi = dynItem - (int)grp * qtp;
    } else
#endif
    if (k < p.tailP) {
      const int rm = (int)p.rotMode;
      const uint32_t t = (uint32_t)(c + k * rm);
      const int b = (rm == 0) ? c : (int)(t - __umulhi(t + 1u, p.invG) * (uint32_t)G);
      const int item = b + k * G;
      if (item >= p.items) return false;
      grp = __umulhi((uint32_t)item + 1u, p.invQ);
      qi = item - (int)grp * qtp;
    } else {
      if (c + k * G >= p.items) return false;
      const int j = k - p.tailP, x = j * G + c;
      const int u = j * p.tailE + min(c, p.tailE), v = x - u;
      const int D = min(u, p.tailHA) + min(v, p.tailHB);
      if ((c < p.tailE) ? (u < p.tailHA) : (v < p.tailHB)) {
        const uint32_t loc = __umulhi((uint32_t)D + 1u, p.invF);
        grp = (uint32_t)p.tailG0 + loc;
        qi = D - (int)loc * nTrip;
      } else {
        const int rr = x - D;
        const uint32_t loc = __umulhi((uint32_t)rr + 1u, p.invS);
        grp = (uint32_t)p.tailG0 + loc;
        qi = nTrip + rr - (int)loc * nPair;
      }
    }
    if constexpr (ROW_HEADS) {
      if (heads == 4 && qOrdK) {
        const int g = (int)grp;
        const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
        h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
      } else if (heads == 4) {
        row0 = (int)(grp >> 2) * 4; h = (int)(grp & 3u);
      } else {
        const int rg = (int)__umulhi(grp + 1u, p.invH);
        h = (int)grp - rg * heads; row0 = rg * 4;
      }
    } else {
      h = (int)__umulhi(grp + 1u, p.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 4 + (qi - nTrip) * 3) : (qi * 4)) * BQ;
    return true;
  };
  auto getItemMask = [&](int q0, int row0, int h, bool isPair) -> uint32_t {
    if constexpr (!SPARSE) { return 0xffffffffu; }
    if (row0 >= p.rows) {
      const uint32_t padFull = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
      uint32_t mPad = 7u;
      if constexpr (LAST < 64) { mPad |= (1u << (tiles - 1)); }
      return mPad & padFull;
    }
    const uint32_t* buf = reinterpret_cast<const uint32_t*>(p.qBias);
    const bool isRg4 = (buf[0] == 2u);
    const int qt0 = q0 >> 6;
    const int nq = (P8 && isPair) ? 2 : ((P8T ? isTri(isPair, q0) : (!P8 && isPair)) ? 3 : 4);
    const uint32_t* base = buf + 16 + ((isRg4 ? ((row0 >> 2) * heads) : 0) + h) * 32 + qt0;
    uint32_t m = base[0];
    if (qt0 + 1 < qt1) m |= base[1];
    if (nq > 2 && qt0 + 2 < qt1) m |= base[2];
    if (nq > 3 && qt0 + 3 < qt1) m |= base[3];
    if constexpr (P8) {
      if (isRg4 && isPair && row0 + 4 < p.rows) {
        const uint32_t* base2 = base + heads * 32;
        m |= base2[0];
        if (qt0 + 1 < qt1) m |= base2[1];
      }
    }
    const uint32_t spDiag = buf[1];
    if (spDiag & 2u) {
      const int rt = row0 >> 6;
      if (rt < tiles) m |= (1u << rt);
      if (spDiag & 8u) { if (rt > 0) m |= (1u << (rt - 1)); if (rt + 1 < tiles) m |= (1u << (rt + 1)); }
      if (P8 && isPair && row0 + 4 < p.rows) {
        const int rt2 = (row0 + 4) >> 6;
        if (rt2 < tiles) m |= (1u << rt2);
        if (spDiag & 8u) { if (rt2 > 0) m |= (1u << (rt2 - 1)); if (rt2 + 1 < tiles) m |= (1u << (rt2 + 1)); }
      }
    }
    // Match the 16-bit #1270 rule in direct reads and in itemPlan8K.
    if constexpr (LAST < 64) { if (!(spDiag & 32u) || buf[6] != 0u) m |= (1u << (tiles - 1)); }
    const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    m &= fullM;
    const bool twoFull = spDiag == (2u | 96u | 128u) && !(m & (1u << (tiles - 1))) && __popc(m) == 2;
    const int minPop = (buf[6] != 0u || twoFull) ? 2 : 3;
    if (__popc(m) < minPop) m = (m | ((minPop == 2) ? 3u : 7u)) & fullM;
    return m;
  };
