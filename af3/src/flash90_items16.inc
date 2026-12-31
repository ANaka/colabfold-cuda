// The item map and key-tile mask of streamRows16_4x4K, shared with the list kernels (itemTable16K, itemPlan16K): see flash90_items8.inc.
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    if constexpr (LIST) {   // (the planner's list: first query mask word of the item | query tiles << 16; 0 = done)
      if (k >= 64) return false;
      const uint32_t d = jobs[k];
      if (!d) return false;
      const uint32_t w = (d & 0xffffu) - 16u;
      h = (w >> 5) & 3u; row0 = (w >> 5) & ~3u; q0 = (w & 31u) * BQ;
      isPair = (d >> 16) == (P8 ? 2u : 3u);
      return true;
    }
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
    if constexpr (DYN_T) {
      (void)k; (void)G;
      if constexpr (P8) {
        const int p8FullQ = qt1 / 4, p8PerG8 = 2 * p8FullQ + 1, p8Rg8 = (p.rows + 7) / 8;
        if ((unsigned)dynItem >= (unsigned)p.items) return false;
        const uint32_t grp = __umulhi((uint32_t)dynItem + 1u, p.invQ);
        const int qi = dynItem - (int)grp * p8PerG8;
        int g8;
        if constexpr (ROW_HEADS) {
          if (heads == 4) { g8 = (int)(grp >> 2); h = (int)(grp & 3u); }
          else { g8 = (int)__umulhi(grp + 1u, p.invH); h = (int)grp - g8 * heads; }
        } else {
          h = (int)__umulhi(grp + 1u, p.invRg); g8 = (int)grp - h * p8Rg8;
        }
        if (qi < p8FullQ) { isPair = false; row0 = g8 * 8; q0 = qi * 4 * BQ; }
        else if (qi < 2 * p8FullQ) { isPair = false; row0 = g8 * 8 + 4; q0 = (qi - p8FullQ) * 4 * BQ; }
        else { isPair = true; row0 = g8 * 8; q0 = p8FullQ * 4 * BQ; }
        return true;
      }
      if constexpr (SPLIT) {
        if constexpr (QUAD_Q6) {
          if ((unsigned)dynItem >= (unsigned)p.items) return false;
          const uint32_t grp = (uint32_t)(dynItem >> 2);
          const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, p.invH);
          h = (int)grp - rg * heads; row0 = rg * 4; q0 = ((dynItem - rg) & 3) * (4 * BQ); isPair = false;
          return true;
        }
        return split16ItemDyn(p, dynItem, heads, q0, row0, h, isPair);
      }
      if ((unsigned)dynItem >= (unsigned)p.items) return false;
      const uint32_t grp = __umulhi((uint32_t)dynItem + 1u, p.invQ);
      const int qi = dynItem - (int)grp * qtp;
      if constexpr (ROW_HEADS) {
        int rg;
        if (heads == 4) { rg = (int)(grp >> 2); h = (int)(grp & 3u); }
        else { rg = (int)__umulhi(grp + 1u, p.invH); h = (int)grp - rg * heads; }
        row0 = rg * 4;
        if constexpr (HPAIR) {
          if (heads == 4) {
            const int x = 2 * rg + (h >> 1), u = (x >= rg4) ? 1 : 0;
            row0 = 4 * (x - u * rg4); h = 2 * u + (h & 1);
          }
        }
      } else {
        h = (int)__umulhi(grp + 1u, p.invRg);
        row0 = ((int)grp - h * rg4) * 4;
      }
      isPair = (qi >= nTrip);
      q0 = (isPair ? (nTrip * 4 + (qi - nTrip) * 3) : (qi * 4)) * BQ;
      return true;
    } else {
#endif
    const int c = (int)blockIdx.x;
    if constexpr (P8) {
      const int p8FullQ = qt1 / 4, p8PerG8 = 2 * p8FullQ + 1, p8Rg8 = (p.rows + 7) / 8;
      int item;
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
        if (heads == 4) { g8 = (int)(grp >> 2); h = (int)(grp & 3u); }
        else { g8 = (int)__umulhi(grp + 1u, p.invH); h = (int)grp - g8 * heads; }
      } else {
        h = (int)__umulhi(grp + 1u, p.invRg); g8 = (int)grp - h * p8Rg8;
      }
      if (qi < p8FullQ) { isPair = false; row0 = g8 * 8; q0 = qi * 4 * BQ; }
      else if (qi < 2 * p8FullQ) { isPair = false; row0 = g8 * 8 + 4; q0 = (qi - p8FullQ) * 4 * BQ; }
      else { isPair = true; row0 = g8 * 8; q0 = p8FullQ * 4 * BQ; }
      return true;
    }
    if constexpr (SPLIT) {
      if constexpr (QUAD_Q6) {
        const int item = c + k * G;
        if (item >= p.items) return false;
        const uint32_t grp = (uint32_t)(item >> 2);
        const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, p.invH);
        // (#1256, ChatGPT's deal + fable's test: G is a multiple of 4 here, so item & 3 gave every CTA ONE query quarter for the whole
        //  launch; with sparse masks the quarters cost unequal work. Rotate the quartet by its row group: same items, same bytes,
        //  other owners. Sparse forms only)
        h = (int)grp - rg * heads; row0 = rg * 4; q0 = ((SPARSE ? (item - rg) : item) & 3) * (4 * BQ); isPair = false;
        return true;
      }
      return split16Item(p, k, c, G, heads, q0, row0, h, isPair);
    }
    uint32_t grp;
    int qi;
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
      int rg;
      if (heads == 4) { rg = (int)(grp >> 2); h = (int)(grp & 3u); }
      else { rg = (int)__umulhi(grp + 1u, p.invH); h = (int)grp - rg * heads; }
      row0 = rg * 4;
      if constexpr (HPAIR) {
        if (heads == 4) {
          const int x = 2 * rg + (h >> 1), u = (x >= rg4) ? 1 : 0;
          row0 = 4 * (x - u * rg4); h = 2 * u + (h & 1);
        }
      }
    } else {
      h = (int)__umulhi(grp + 1u, p.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 4 + (qi - nTrip) * 3) : (qi * 4)) * BQ;
    return true;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
    }
#endif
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
    const int nq = (P8 && isPair) ? 2 : ((!P8 && isPair) ? 3 : 4);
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
      if constexpr (P8) {
        if (isPair && row0 + 4 < p.rows) {
          const int rt2 = (row0 + 4) >> 6;
          if (rt2 < tiles) m |= (1u << rt2);
          if (spDiag & 8u) { if (rt2 > 0) m |= (1u << (rt2 - 1)); if (rt2 + 1 < tiles) m |= (1u << (rt2 + 1)); }
        }
      }
    }
    if constexpr (LAST < 64) { if (!(buf[1] & 32u) || buf[6] != 0u) m |= (1u << (tiles - 1)); }     // (#1270: tail optional)
    const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    m &= fullM;
    const int minPop = (buf[6] != 0u && m != fullM) ? 2 : 3;
    if (__popc(m) < minPop) m = (m | ((minPop == 2) ? 3u : 7u)) & fullM;
    return m;
  };
