/* HeuristicBot rollouts for search: deal the hidden cards, play a few moves, let HeuristicBot go on, encode the end.
 *
 * A translation of catan/engine/game.py, catan/rl/fast_rollout.py and catan/rl/encode.py for trades-off play after setup
 * with four seats, and of determinize() in catan/rl/search.py. Every tie, rounding step and random draw must match the
 * Python code: tests/native_rollout compares them. Python calls the functions marked API. Nothing global changes after `setup`.
 */
#include <immintrin.h>
#include <intrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef SOURCE
#define SOURCE "unknown"
#endif
#define API __declspec(dllexport)
#define N 4
enum { PRE = 2, DISCARDING, ROBBING, MAIN, FREEING, OVER };
enum { ROLL, END_TURN, BUY_DEV, KNIGHT, ROAD_BUILDING, ROAD,
       SETTLEMENT = ROAD + 72, CITY = SETTLEMENT + 54, DISCARD = CITY + 54, MONOPOLY = DISCARD + 5,
       PLENTY = MONOPOLY + 5, TRADE = PLENTY + 15, ROBBER = TRADE + 20, SINGLE_PLENTY = ROBBER + 95 };
enum { GENERIC = 5, INPUTS = 19 * 9 + 54 * 21 + 72 * 4 + 91 };

typedef struct { int8_t tile_v[19][6], vertex_t[54][3], vertex_e[54][3], vertex_n[54][3], edge_v[72][2]; } Topology;
typedef struct { double value[5], diversity, scarcity, generic_port, specific_port, discount, leader, steal, monopoly; } Weights;
typedef struct { int8_t terrain[19], number[19], harbor[54]; } Island;
/* The order of the fields is the order in which native.py packs them. */
typedef struct {
    int8_t owners[54], buildings[54], roads[72], hand[N][5], bank[5], rates[N][5], cards[N][5], bought[5],
        knights[N], lengths[N], pending[N], deck[25],
        deck_size, robber, phase, current, owner, dice, played, free, army, longest, winner, setup_index;
} Packed;
typedef struct { Packed s; int turn, max_turns; } State;
typedef struct { uint32_t mt[624]; uint32_t at; } Twister;
typedef struct { Twister random; const int8_t *script; } Dice; /* A script lists indices into the 36 ordered rolls. */

static Topology T;
static Weights W;
static int compensated;
static const int PIPS[13] = {0, 0, 1, 2, 3, 4, 5, 0, 5, 4, 3, 2, 1};
static const int COST[4][5] = {{0, 0, 0, 2, 3}, {1, 1, 1, 1, 0}, {0, 0, 1, 1, 1}, {1, 1, 0, 0, 0}};
enum { FOR_CITY, FOR_SETTLEMENT, FOR_DEV, FOR_ROAD };

API const char *source(void) { return SOURCE; }
API int packed_size(void) { return (int)sizeof(Packed); }
API void setup(const int8_t *topology, const double *weights, int python_sums) {
    memcpy(&T, topology, sizeof T);
    memcpy(&W, weights, sizeof W);
    compensated = python_sums;
}

/* ---- random.Random ---- */
static uint32_t draw(Twister *r) {
    uint32_t y;
    if (r->at >= 624) {
        uint32_t *m = r->mt;
        for (int k = 0; k < 624; k++) {
            y = (m[k] & 0x80000000u) | (m[(k + 1) % 624] & 0x7fffffffu);
            m[k] = m[(k + 397) % 624] ^ (y >> 1) ^ (y & 1 ? 0x9908b0dfu : 0);
        }
        r->at = 0;
    }
    y = r->mt[r->at++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    return y ^ (y >> 18);
}
static int below(Twister *r, int n) { /* _randbelow_with_getrandbits */
    int bits = 0, x;
    while (n >> bits) bits++;
    do x = (int)(draw(r) >> (32 - bits)); while (x >= n);
    return x;
}

/* ---- rules ---- */
static int touches(const Packed *s, int p, int v) { /* number of p's roads at v */
    int n = 0;
    for (int i = 0; i < 3; i++) { int e = T.vertex_e[v][i]; n += e >= 0 && s->roads[e] == p; }
    return n;
}
static int vacant(const Packed *s, int v) {
    if (s->owners[v] != -1) return 0;
    for (int i = 0; i < 3; i++) { int u = T.vertex_n[v][i]; if (u >= 0 && s->owners[u] != -1) return 0; }
    return 1;
}
static int on_tile(const Packed *s, int t, int p) {
    for (int i = 0; i < 6; i++) if (s->owners[T.tile_v[t][i]] == p) return 1;
    return 0;
}
static void count(const Packed *s, int p, int *settlements, int *cities) {
    int a = 0, b = 0;
    for (int v = 0; v < 54; v++) if (s->owners[v] == p) { if (s->buildings[v] == 2) b++; else a++; }
    *settlements = a, *cities = b;
}
static int road_count(const Packed *s, int p) {
    int n = 0;
    for (int e = 0; e < 72; e++) n += s->roads[e] == p;
    return n;
}
static int road_moves(const Packed *s, int p, int *out) { /* edges in ascending order */
    int n = 0;
    if (road_count(s, p) == 15) return 0;
    for (int e = 0; e < 72; e++) {
        if (s->roads[e] != -1) continue;
        for (int k = 0; k < 2; k++) {
            int v = T.edge_v[e][k], who = s->owners[v];
            if (who == p || (who == -1 && touches(s, p, v))) { out[n++] = e; break; }
        }
    }
    return n;
}
static int holder(const int8_t *scores, int incumbent, int threshold) {
    int best = 0, ties = 0, at = -1;
    for (int p = 0; p < N; p++) if (scores[p] > best) best = scores[p];
    if (best < threshold) return -1;
    if (incumbent != -1 && scores[incumbent] == best) return incumbent;
    for (int p = 0; p < N; p++) if (scores[p] == best) { if (!ties++) at = p; }
    return ties == 1 ? at : -1;
}
static int walk(const Packed *s, int p, int v, uint8_t *used, int started) {
    int best = 0;
    if (started && s->owners[v] != -1 && s->owners[v] != p) return 0;
    for (int i = 0; i < 3; i++) {
        int e = T.vertex_e[v][i];
        if (e < 0 || s->roads[e] != p || used[e]) continue;
        used[e] = 1;
        int n = 1 + walk(s, p, T.vertex_n[v][i], used, 1);
        used[e] = 0;
        if (n > best) best = n;
    }
    return best;
}
static void update_roads(Packed *s, int p) {
    uint8_t used[72] = {0};
    int best = 0;
    for (int v = 0; v < 54; v++) if (touches(s, p, v)) { int n = walk(s, p, v, used, 0); if (n > best) best = n; }
    s->lengths[p] = (int8_t)best;
    s->longest = (int8_t)holder(s->lengths, s->longest, 5);
}
static int won(const Packed *s, int p) {
    int a, b;
    count(s, p, &a, &b);
    return a + 2 * b + s->cards[p][4] + 2 * (s->longest == p) + 2 * (s->army == p) >= 10;
}
static void pay(Packed *s, int p, const int *cost) {
    for (int r = 0; r < 5; r++) s->hand[p][r] -= (int8_t)cost[r], s->bank[r] += (int8_t)cost[r];
}
static void next_discard(Packed *s) {
    for (int p = 0; p < N; p++) if (s->pending[p]) { s->phase = DISCARDING, s->current = (int8_t)p; return; }
    s->phase = ROBBING, s->current = s->owner;
}
static void roll(Packed *s, const Island *b, Dice *dice) {
    int k = dice->script ? *dice->script++ : below(&dice->random, 36);
    s->dice = (int8_t)(k / 6 + k % 6 + 2);
    if (s->dice == 7) {
        for (int p = 0; p < N; p++) {
            int n = 0;
            for (int r = 0; r < 5; r++) n += s->hand[p][r];
            s->pending[p] = (int8_t)(n > 7 ? n / 2 : 0);
        }
        next_discard(s);
        return;
    }
    int claims[5][N] = {0};
    for (int t = 0; t < 19; t++) {
        if (b->number[t] != s->dice || t == s->robber) continue;
        for (int i = 0; i < 6; i++) {
            int v = T.tile_v[t][i];
            if (s->owners[v] != -1) claims[b->terrain[t]][s->owners[v]] += s->buildings[v];
        }
    }
    for (int r = 0; r < 5; r++) {
        int total = 0, players = 0;
        for (int p = 0; p < N; p++) total += claims[r][p], players += claims[r][p] > 0;
        if (players > 1 && total > s->bank[r]) continue;
        for (int p = 0; p < N; p++) {
            int n = claims[r][p] < s->bank[r] ? claims[r][p] : s->bank[r];
            s->hand[p][r] += (int8_t)n, s->bank[r] -= (int8_t)n;
        }
    }
    s->phase = MAIN;
}
static void settle(Packed *s, const Island *b, int p, int v) {
    int port = b->harbor[v];
    s->owners[v] = (int8_t)p, s->buildings[v] = 1;
    if (port == GENERIC) { for (int r = 0; r < 5; r++) if (s->rates[p][r] > 3) s->rates[p][r] = 3; }
    else if (port != -1) s->rates[p][port] = 2;
    for (int i = 0; i < 3; i++) {
        int e = T.vertex_e[v][i], q = e < 0 ? -1 : s->roads[e];
        if (q != -1 && q != p && touches(s, q, v) >= 2) { update_roads(s, q); break; }
    }
}
static void back(Packed *s) { s->phase = s->dice ? MAIN : PRE; }

static void apply(State *g, const Island *b, int i, Twister *steals, Dice *dice) {
    Packed *s = &g->s;
    int p = s->current, edges[72];
    if (i == ROLL) { roll(s, b, dice); return; }
    if (i == END_TURN) {
        if (g->turn >= g->max_turns) { s->phase = OVER; return; }
        g->turn++;
        s->current = s->owner = (int8_t)((p + 1) % N);
        s->dice = s->played = 0;
        memset(s->bought, 0, sizeof s->bought);
        s->phase = PRE;
        if (s->longest == s->owner && won(s, s->owner)) s->phase = OVER, s->winner = s->owner;
        return;
    }
    if (s->phase == DISCARDING) {
        s->hand[p][i - DISCARD]--, s->bank[i - DISCARD]++;
        if (!--s->pending[p]) next_discard(s);
        return;
    }
    if (s->phase == ROBBING) {
        int victim = (i - ROBBER) % 5 - 1;
        s->robber = (int8_t)((i - ROBBER) / 5);
        if (victim != -1) {
            int n = 0, k;
            for (int r = 0; r < 5; r++) n += s->hand[victim][r];
            k = below(steals, n);
            for (int r = 0; r < 5; r++) {
                k -= s->hand[victim][r];
                if (k < 0) { s->hand[victim][r]--, s->hand[p][r]++; break; }
            }
        }
        back(s);
        return;
    }
    if (i >= TRADE && i < ROBBER) {
        int give = (i - TRADE) / 4, take = (i - TRADE) % 4, rate = s->rates[p][give];
        take += take >= give;
        s->hand[p][give] -= (int8_t)rate, s->bank[give] += (int8_t)rate;
        s->hand[p][take]++, s->bank[take]--;
        return;
    }
    if (i >= ROAD && i < SETTLEMENT) {
        if (s->phase == MAIN) pay(s, p, COST[FOR_ROAD]);
        s->roads[i - ROAD] = (int8_t)p;
        update_roads(s, p);
        if (s->phase == FREEING && (!--s->free || !road_moves(s, p, edges))) s->free = 0, back(s);
    } else if (i >= SETTLEMENT && i < CITY) {
        if (s->phase == MAIN) pay(s, p, COST[FOR_SETTLEMENT]);
        settle(s, b, p, i - SETTLEMENT);
    } else if (i >= CITY && i < DISCARD) {
        pay(s, p, COST[FOR_CITY]);
        s->buildings[i - CITY] = 2;
    } else if (i == BUY_DEV) {
        pay(s, p, COST[FOR_DEV]);
        int card = s->deck[--s->deck_size];
        s->cards[p][card]++, s->bought[card]++;
    } else {
        s->played = 1;
        if (i == KNIGHT) {
            s->cards[p][0]--, s->knights[p]++;
            s->army = (int8_t)holder(s->knights, s->army, 3);
            s->phase = ROBBING;
        } else if (i == ROAD_BUILDING) {
            int left = 15 - road_count(s, p);
            s->cards[p][1]--;
            s->free = (int8_t)(left < 2 ? left : 2);
            s->phase = FREEING;
        } else if (i >= MONOPOLY && i < PLENTY) {
            int r = i - MONOPOLY;
            s->cards[p][3]--;
            for (int q = 0; q < N; q++) if (q != p) s->hand[p][r] += s->hand[q][r], s->hand[q][r] = 0;
        } else {
            int pair[2] = {i - SINGLE_PLENTY, -1};
            if (i < TRADE) {
                int k = i - PLENTY, a = 0;
                while (k >= 5 - a) k -= 5 - a, a++;
                pair[0] = a, pair[1] = a + k;
            }
            s->cards[p][2]--;
            for (int k = 0; k < 2; k++) if (pair[k] != -1) s->bank[pair[k]]--, s->hand[p][pair[k]]++;
        }
    }
    if (won(s, p)) s->winner = (int8_t)p, s->phase = OVER;
}

/* ---- HeuristicBot ---- */
typedef struct { const Packed *s; const Island *b; int p, income[5], settlements, cities; } Seat;

static Seat sit(const Packed *s, const Island *b, int p) {
    Seat x = {s, b, p, {0}, 0, 0};
    for (int v = 0; v < 54; v++) {
        if (s->owners[v] != p) continue;
        for (int i = 0; i < 3; i++) {
            int t = T.vertex_t[v][i];
            if (t >= 0 && b->terrain[t] >= 0) x.income[b->terrain[t]] += s->buildings[v] * PIPS[b->number[t]];
        }
    }
    count(s, p, &x.settlements, &x.cities);
    return x;
}
static double site(const Seat *x, int v, int upgrade) {
    int kinds[3], made[3], n = 0, port = x->b->harbor[v];
    double score = 0, lost = 0;
    for (int i = 0; i < 3; i++) {
        int t = T.vertex_t[v][i], r = t < 0 ? -1 : x->b->terrain[t], k = 0;
        if (r < 0) continue;
        while (k < n && kinds[k] != r) k++;
        if (k == n) kinds[n] = r, made[n++] = 0;
        made[k] += PIPS[x->b->number[t]];
    }
    for (int k = 0; k < n; k++) { /* sum() of floats, which Python 3.12 made compensated */
        double term = made[k] * W.value[kinds[k]] + W.scarcity / (1 + x->income[kinds[k]]), t = score + term;
        if (k && compensated) lost += fabs(score) >= fabs(term) ? (score - t) + term : (term - t) + score;
        score = t;
    }
    if (lost != 0) score += lost;
    if (upgrade) return score;
    score += W.diversity * n;
    if (port == GENERIC) {
        for (int r = 0; r < 5; r++) if (x->s->rates[x->p][r] > 3) { score += W.generic_port; break; }
    } else if (port >= 0 && x->s->rates[x->p][port] > 2) {
        int here = 0;
        for (int k = 0; k < n; k++) if (kinds[k] == port) here = made[k];
        score += W.specific_port * (x->income[port] + here);
    }
    return score;
}
static double road(const Seat *x, int edge) {
    const Packed *s = x->s;
    double best = 0;
    for (int k = 0; k < 2; k++) {
        int start = T.edge_v[edge][k], end = T.edge_v[edge][1 - k], degree = touches(s, x->p, start);
        if (s->owners[start] != x->p && !(s->owners[start] == -1 && degree)) continue;
        if (s->owners[end] != -1 || touches(s, x->p, end)) continue;
        double score = vacant(s, end) ? site(x, end, 0) : 0;
        for (int i = 0; i < 3; i++) {
            int e = T.vertex_e[end][i], v = T.vertex_n[end][i];
            if (e < 0 || e == edge || s->roads[e] != -1 || !vacant(s, v) || touches(s, x->p, v)) continue;
            double further = W.discount * site(x, v, 0);
            if (further > score) score = further;
        }
        score += .5 * (degree == 1);
        if (score > best) best = score;
    }
    return best;
}
static int best_road(const Seat *x, const int *edges, int n) {
    int at = 0;
    double best = 0;
    for (int i = 0; i < n; i++) { double y = road(x, edges[i]); if (!i || y > best) best = y, at = edges[i]; }
    return ROAD + at;
}
static int open_site(const Seat *x, int v) { return touches(x->s, x->p, v) && vacant(x->s, v); }
static int goals(const Seat *x) { /* bit k for COST[k], most wanted first */
    const Packed *s = x->s;
    int out = x->settlements && x->cities < 4 ? 1 << FOR_CITY : 0;
    if (x->settlements < 5) for (int v = 0; v < 54; v++) if (open_site(x, v)) { out |= 1 << FOR_SETTLEMENT; break; }
    if (s->deck_size) out |= 1 << FOR_DEV;
    if (road_count(s, x->p) < 15) out |= 1 << FOR_ROAD;
    return out;
}
static int bank_trade(const Seat *x, const int *cost) {
    const int8_t *hand = x->s->hand[x->p], *rates = x->s->rates[x->p];
    int shortage = 0, spare = 0, give = -1, take = -1;
    for (int r = 0; r < 5; r++) {
        int n = cost[r] - hand[r];
        if (n > 0) {
            if (n > x->s->bank[r]) return -1;
            shortage += n;
            if (take < 0 || x->income[r] < x->income[take]) take = r;
        } else {
            n = -n / rates[r];
            spare += n;
            if (n && (give < 0 || rates[r] < rates[give] || (rates[r] == rates[give] && x->income[r] > x->income[give])))
                give = r;
        }
    }
    if (!shortage || spare < shortage) return -1;
    return TRADE + 4 * give + take - (take > give);
}
static int plenty(const Packed *s, int p, const int *cost) {
    int need[5], total = 0, supply = 0;
    for (int r = 0; r < 5; r++) {
        need[r] = cost[r] > s->hand[p][r] ? cost[r] - s->hand[p][r] : 0;
        total += need[r], supply += s->bank[r];
    }
    if (total < 1 || total > 2 || !supply) return -1;
    if (supply == 1) {
        for (int r = 0; r < 5; r++) if (s->bank[r]) return total == 1 && need[r] ? SINGLE_PLENTY + r : -1;
    }
    for (int a = 0, i = PLENTY; a < 5; a++) for (int b = a; b < 5; b++, i++) {
        if (!s->bank[a] || s->bank[b] <= (a == b)) continue;
        int fits = 1;
        for (int r = 0; r < 5; r++) fits &= (a == r) + (b == r) >= need[r];
        if (fits) return i;
    }
    return -1;
}
static int place_robber(const Packed *s, const Island *b, int p) {
    int visible[N], choice = -1, best_safe = 0, held[N];
    double best = 0;
    for (int q = 0; q < N; q++) {
        int a, c;
        count(s, q, &a, &c);
        visible[q] = a + 2 * c + 2 * (s->longest == q) + 2 * (s->army == q);
        held[q] = 0;
        if (q != p) for (int r = 0; r < 5; r++) held[q] += s->hand[q][r];
    }
    for (int t = 0; t < 19; t++) {
        if (t == s->robber) continue;
        double base = 0;
        int safe = !on_tile(s, t, p), victims = 0;
        for (int i = 0; i < 6; i++) {
            int v = T.tile_v[t][i], who = s->owners[v];
            if (who == -1 || who == p) continue;
            base += PIPS[b->number[t]] * s->buildings[v] + W.leader * visible[who];
            if (held[who]) victims |= 1 << who;
        }
        for (int q = -1; q < N; q++) {
            if (q < 0 ? victims != 0 : !(victims >> q & 1)) continue;
            double score = base + (q < 0 ? 0. : W.steal + W.leader * visible[q]);
            if (choice < 0 || safe > best_safe || (safe == best_safe && score > best))
                best_safe = safe, best = score, choice = ROBBER + 5 * t + q + 1;
        }
    }
    return choice;
}
static int discard(const Packed *s, const Island *b, int p) {
    Seat x = sit(s, b, p);
    int wanted = goals(&x), cost = -1, fewest = 0, at = -1;
    for (int k = 0; k < 4; k++) {
        if (!(wanted >> k & 1)) continue;
        int n = k == FOR_ROAD;
        for (int r = 0; r < 5; r++) if (COST[k][r] > s->hand[p][r]) n += COST[k][r] - s->hand[p][r];
        if (cost < 0 || n < fewest) cost = k, fewest = n;
    }
    if (cost < 0) cost = FOR_CITY;
    for (int r = 0; r < 5; r++) {
        if (!s->hand[p][r]) continue;
        int d = at < 0 ? 1 : (s->hand[p][r] - COST[cost][r]) - (s->hand[p][at] - COST[cost][at]);
        if (d > 0 || (!d && x.income[r] > x.income[at])) at = r;
    }
    return DISCARD + at;
}
static int choose(const Packed *s, const Island *b) {
    int p = s->current, edges[72], n, move;
    const int8_t *cards = s->cards[p], *hand = s->hand[p], *fresh = s->bought;
    if (s->phase == ROBBING) return place_robber(s, b, p);
    if (s->phase == DISCARDING) return discard(s, b, p);
    if (s->phase == FREEING) { Seat x = sit(s, b, p); n = road_moves(s, p, edges); return best_road(&x, edges, n); }
    if (!s->played && cards[0] > fresh[0] && (s->army != p || on_tile(s, s->robber, p))) return KNIGHT;
    if (s->phase == PRE) return ROLL;

    int lucky = !s->played && cards[2] > fresh[2], tradable = 0;
    if (!s->played && cards[3] > fresh[3]) {
        int most = -1, at = 0;
        for (int r = 0; r < 5; r++) { int k = 19 - s->bank[r] - hand[r]; if (k > most) most = k, at = r; }
        if (most >= W.monopoly) return MONOPOLY + at;
    }
    if (!s->played && cards[1] > fresh[1] && road_moves(s, p, edges)) return ROAD_BUILDING;
    for (int r = 0; r < 5; r++) tradable |= hand[r] >= s->rates[p][r];
    if (!lucky && !tradable && !(hand[0] && hand[1]) && !(hand[3] && hand[4])) return END_TURN;

    Seat x = sit(s, b, p);
    int wanted = goals(&x);
    for (int k = 0; k < 4; k++) {
        if (k == FOR_ROAD && wanted >> FOR_SETTLEMENT & 1) break; /* Save wood and brick for the open site. */
        if (!(wanted >> k & 1)) continue;
        int ready = 1;
        for (int r = 0; r < 5; r++) ready &= hand[r] >= COST[k][r];
        if (ready) {
            if (k == FOR_DEV) return BUY_DEV;
            if (k == FOR_ROAD) {
                if ((n = road_moves(s, p, edges)) != 0) return best_road(&x, edges, n);
            } else {
                int at = -1;
                double best = 0;
                for (int v = 0; v < 54; v++) {
                    if (k == FOR_CITY ? s->owners[v] != p || s->buildings[v] != 1 : !open_site(&x, v)) continue;
                    double y = site(&x, v, k == FOR_CITY);
                    if (at < 0 || y > best) at = v, best = y;
                }
                return (k == FOR_CITY ? CITY : SETTLEMENT) + at;
            }
        }
        if (lucky && (move = plenty(s, p, COST[k])) >= 0) return move;
        if (tradable && (move = bank_trade(&x, COST[k])) >= 0) return move;
    }
    return END_TURN;
}

/* ---- encode() ---- */
static void encode(const State *g, const float *land, int me, float *out) {
    const Packed *s = &g->s;
    float *tiles = out, *vertices = tiles + 19 * 9, *edges = vertices + 54 * 21, *x = edges + 72 * 4;
    int visible[N];
    memcpy(out, land, (19 * 9 + 54 * 21) * sizeof *out);
    memset(edges, 0, 72 * 4 * sizeof *out);
    tiles[s->robber * 9 + 8] = 1;
    for (int v = 0; v < 54; v++)
        if (s->owners[v] >= 0) vertices[v * 21 + (s->owners[v] - me + N) % N + 4 * (s->buildings[v] - 1)] = 1;
    for (int i = 0; i < 6; i++) vertices[T.tile_v[s->robber][i] * 21 + 15] = 1;
    for (int e = 0; e < 72; e++) if (s->roads[e] >= 0) edges[e * 4 + (s->roads[e] - me + N) % N] = 1;
    for (int r = 0; r < 5; r++) *x++ = (float)(s->hand[me][r] / 10.);
    for (int r = 0; r < 5; r++) *x++ = (float)(s->cards[me][r] / 10.);
    for (int r = 0; r < 5; r++) *x++ = (float)((me == s->owner ? s->bought[r] : 0) / 10.);
    for (int r = 0; r < 5; r++) *x++ = (float)(s->bank[r] / 19.);
    for (int p = 0; p < N; p++) {
        int a, c;
        count(s, p, &a, &c);
        visible[p] = a + 2 * c + 2 * (s->longest == p) + 2 * (s->army == p);
    }
    for (int seat = 0; seat < N; seat++) {
        int p = (me + seat) % N, hand = 0, cards = 0;
        for (int r = 0; r < 5; r++) hand += s->hand[p][r], cards += s->cards[p][r];
        *x++ = (float)(hand / 20.), *x++ = (float)(cards / 10.), *x++ = (float)(visible[p] / 10.);
        *x++ = (float)(s->lengths[p] / 15.), *x++ = (float)(s->knights[p] / 14.);
        *x++ = (float)(s->longest == p), *x++ = (float)(s->army == p), *x++ = (float)(s->owner == p);
        *x++ = (float)(s->pending[p] / 10.);
        for (int r = 0; r < 5; r++) *x++ = (float)(s->rates[p][r] / 4.);
    }
    for (int phase = 0; phase < 8; phase++) *x++ = (float)(s->phase == phase);
    *x++ = (float)((visible[me] + s->cards[me][4]) / 10.), *x++ = (float)((double)g->turn / g->max_turns);
    *x++ = (float)(s->dice / 12.), *x++ = (float)(s->setup_index / 8.), *x++ = (float)(s->free / 2.);
    *x++ = (float)(s->deck_size / 25.), *x++ = (float)(s->played != 0);
}

static int same_turn(const Packed *a, const Packed *b) { /* turn_plans.reached */
#define SAME(field) !memcmp(&a->field, &b->field, sizeof a->field)
    return SAME(hand) && SAME(cards) && SAME(owners) && SAME(buildings) && SAME(roads) && a->deck_size == b->deck_size
        && !memcmp(a->deck, b->deck, a->deck_size) && a->robber == b->robber && a->phase == b->phase && SAME(knights);
}

enum { MOST_ARMS = 64 };
typedef struct {
    const Island *island;
    const float *land;
    int arms, p, end, seat_count, merge;
    const int16_t *moves;      /* Arm j is moves[starts[j]..starts[j + 1]]. */
    const int32_t *starts, *seats;
    const uint8_t *closes;     /* whether the arm passes the turn after its moves */
} Plan;

/* Play every arm from one world until `p` is in the main phase at or after turn `end`, or the game is over.
 *
 * All arms share the steals and the dice. With a `script`, the dice follow it instead of `random`; the caller checks its length.
 * With `merge`, an arm that reaches the same position as an earlier one is not played on; same[j] names that one.
 * winners[j] is -2 for an unfinished game, whose features follow for each of `seats`. Returns the number of feature rows.
 */
static int play_world(const State *world, const Plan *x, const Twister *steal_start, const Twister *random, const int8_t *script,
                      int32_t *same, int32_t *winners, float *features) {
    Packed reached[MOST_ARMS];
    int rows = 0;
    for (int j = 0; j < x->arms; j++) {
        State g = *world;
        Twister steals = *steal_start;
        Dice dice;
        dice.script = script;
        if (!script) dice.random = *random;
        for (int i = x->starts[j]; i < x->starts[j + 1] && g.s.phase != OVER; i++)
            apply(&g, x->island, x->moves[i], &steals, &dice);
        if (x->closes[j] && g.s.phase == MAIN) apply(&g, x->island, END_TURN, &steals, &dice);
        same[j] = j, winners[j] = -2;
        if (x->merge) {
            reached[j] = g.s;
            for (int i = 0; i < j; i++) if (same[i] == i && same_turn(&reached[i], &g.s)) { same[j] = i; break; }
            if (same[j] != j) continue;
        }
        while (g.s.phase != OVER && !(g.s.phase == MAIN && g.turn >= x->end && g.s.owner == x->p))
            apply(&g, x->island, choose(&g.s, x->island), &steals, &dice);
        if (g.s.phase == OVER) { winners[j] = g.s.winner; continue; }
        for (int k = 0; k < x->seat_count; k++) encode(&g, x->land, x->seats[k], features + (size_t)INPUTS * rows++);
    }
    return rows;
}

/* All arms of one known world. */
API int rollouts(const int8_t *packed, int turn, int max_turns, const Island *island, const float *land,
                 const Twister *steals, const Twister *random, const int8_t *script, int arms, const int16_t *moves,
                 const int32_t *starts, const uint8_t *closes, int p, int end, int seat_count, const int32_t *seats,
                 int merge, int32_t *same, int32_t *winners, float *features) {
    Plan x = {island, land, arms, p, end, seat_count, merge, moves, starts, seats, closes};
    State world;
    if (arms > MOST_ARMS) return -1;
    memcpy(&world.s, packed, sizeof world.s);
    world.turn = turn, world.max_turns = max_turns;
    return play_world(&world, &x, steals, random, script, same, winners, features);
}

/* ---- determinize() ---- */
static void seed_key(Twister *r, const uint32_t *key) { /* r.seed(n) for 128 bits, lowest word first */
    uint32_t *m = r->mt;
    int length = 4, i = 1, j = 0;
    while (length > 1 && !key[length - 1]) length--;
    m[0] = 19650218u;
    for (int k = 1; k < 624; k++) m[k] = 1812433253u * (m[k - 1] ^ (m[k - 1] >> 30)) + (uint32_t)k;
    for (int k = 624; k; k--) {
        m[i] = (m[i] ^ ((m[i - 1] ^ (m[i - 1] >> 30)) * 1664525u)) + key[j] + (uint32_t)j;
        if (++i >= 624) m[0] = m[623], i = 1;
        if (++j >= length) j = 0;
    }
    for (int k = 623; k; k--) {
        m[i] = (m[i] ^ ((m[i - 1] ^ (m[i - 1] >> 30)) * 1566083941u)) - (uint32_t)i;
        if (++i >= 624) m[0] = m[623], i = 1;
    }
    m[0] = 0x80000000u;
    r->at = 624;
}
static void seed_128(Twister *r, Twister *from) { /* r.seed(from.getrandbits(128)) */
    uint32_t key[4];
    for (int k = 0; k < 4; k++) key[k] = draw(from);
    seed_key(r, key);
}
static void shuffle(Twister *r, int8_t *cards, int n) {
    for (int i = n - 1; i > 0; i--) { int j = below(r, i + 1); int8_t x = cards[i]; cards[i] = cards[j], cards[j] = x; }
}
/* One world after the draft, once per path: a seed that orders the deck and then the steals, and `length` scripted rolls. */
API int scripted_rollouts(const int8_t *packed, int turn, int max_turns, const Island *island, const float *land, int paths,
                          const uint32_t *keys, const int8_t *scripts, int length, int p, int end, int32_t *winners,
                          float *features) {
    const int16_t no_moves[1] = {0};
    const int32_t starts[2] = {0, 0}, seat = p;
    const uint8_t closes[1] = {0};
    Plan x = {island, land, 1, p, end, 1, 0, no_moves, starts, &seat, closes};
    State world;
    Twister steals;
    int rows = 0;
    int32_t same;
    memcpy(&world.s, packed, sizeof world.s);
    world.turn = turn, world.max_turns = max_turns;
    for (int k = 0; k < paths; k++) {
        State dealt = world;
        seed_key(&steals, keys + 4 * k);
        shuffle(&steals, dealt.s.deck, dealt.s.deck_size);
        rows += play_world(&dealt, &x, &steals, 0, scripts + (size_t)length * k, &same, winners + k, features + (size_t)INPUTS * rows);
    }
    return rows;
}
/* `known` holds the public state and p's own cards, with empty hands for the others. */
typedef struct { int8_t hands[N], cards[N], visible[N]; } Counts;
static void deal(const State *known, const Counts *c, int p, Twister *random, Twister *steals, State *world) {
    Packed *s = &world->s;
    int8_t cards[95], action[6], deck[25], slots[25];
    int n = 0, actions = 0, size = 0, used, points, deck_points = 0, room = 0, caps[N] = {0}, left[5] = {14, 2, 2, 2, 5};
    *world = *known;
    seed_128(steals, random);
    memset(deck, 0, sizeof deck);
    shuffle(steals, deck, 25); /* State() shuffles its first deck. Only the draws matter. */

    for (int r = 0; r < 5; r++) for (int k = 19 - s->bank[r] - s->hand[p][r]; k > 0; k--) cards[n++] = (int8_t)r;
    shuffle(random, cards, n);
    for (int q = 0; q < N; q++) if (q != p) for (int k = c->hands[q]; k; k--) s->hand[q][cards[--n]]++;

    for (int q = 0; q < N; q++) left[0] -= s->knights[q];
    used = -s->deck_size;
    for (int r = 0; r < 5; r++) left[r] -= s->cards[p][r], used += left[r];
    for (int q = 0; q < N; q++) if (q != p) used -= c->cards[q];
    for (int r = 1; r < 4; r++) for (int k = left[r]; k > 0; k--) action[actions++] = (int8_t)r;
    if (s->phase == FREEING) { /* The road card being played. */
        for (int k = 1; k < actions; k++) action[k - 1] = action[k];
        actions--, used--;
    }
    shuffle(random, action, actions);
    for (int k = used < 0 ? 0 : used; k < actions; k++) deck[size++] = action[k];
    for (int k = left[0]; k > 0; k--) deck[size++] = 0;

    for (int q = 0; q < N; q++) {
        if (q == p) continue;
        caps[q] = 9 - c->visible[q] < 0 ? 0 : 9 - c->visible[q];
        if (caps[q] > c->cards[q]) caps[q] = c->cards[q];
        room += caps[q];
    }
    points = left[4];
    if (room + s->deck_size < points && s->longest != -1 && s->longest != p && s->longest != s->owner) {
        int q = s->longest;
        caps[q] = 11 - c->visible[q] < c->cards[q] ? 11 - c->visible[q] : c->cards[q];
    }
    n = 0;
    for (int q = 0; q < N; q++) if (q != p) for (int k = c->cards[q]; k; k--) slots[n++] = (int8_t)q;
    for (int k = s->deck_size; k; k--) slots[n++] = -1;
    shuffle(random, slots, n);
    for (int k = 0; k < n && points; k++) {
        if (slots[k] == -1) deck_points++;
        else if (s->cards[slots[k]][4] < caps[slots[k]]) s->cards[slots[k]][4]++;
        else continue;
        points--;
    }
    shuffle(random, deck, size);
    for (int q = 0; q < N; q++) if (q != p) for (int k = c->cards[q] - s->cards[q][4]; k > 0; k--) s->cards[q][deck[--size]]++;
    while (deck_points--) deck[size++] = 4;
    shuffle(random, deck, size);
    memset(s->deck, 0, sizeof s->deck);
    memcpy(s->deck, deck, size);
    s->deck_size = (int8_t)size;
}

/* All arms in `worlds` fresh worlds of what seat p knows. `random` is the caller's generator and moves on as in Python:
 * for each world, determinize() and then a 128-bit seed for the dice.
 */
API int dealt_rollouts(const int8_t *packed, int turn, int max_turns, const Counts *counts, Twister *random, int worlds,
                       const Island *island, const float *land, int arms, const int16_t *moves, const int32_t *starts,
                       const uint8_t *closes, int p, int end, int merge, int32_t *same, int32_t *winners, float *features) {
    const int32_t seat = p;
    Plan x = {island, land, arms, p, end, 1, merge, moves, starts, &seat, closes};
    State known, world;
    Twister steals, dice;
    int rows = 0;
    if (arms > MOST_ARMS) return -1;
    memcpy(&known.s, packed, sizeof known.s);
    known.turn = turn, known.max_turns = max_turns;
    for (int w = 0; w < worlds; w++) {
        deal(&known, counts, p, random, &steals, &world);
        seed_128(&dice, random);
        rows += play_world(&world, &x, &steals, &dice, 0, same + w * arms, winners + w * arms, features + (size_t)INPUTS * rows);
    }
    return rows;
}

/* ---- offers ---- */
/* One way a trade could go: p gives `partner` n of card g for m of card t, or nobody trades if `partner` is -1. Then `arms`
 * arms are played until `player` is in the main phase, and `seats` are encoded, up to the first -1. */
typedef struct { int32_t partner, g, n, t, m, arms, player, seats[N]; } Case;

/* Every case in `worlds` fresh worlds of what seat p knows, drawn from `random` as in dealt_rollouts.
 *
 * `pledged` lists `pledges` pairs of a rival and the m cards of kind t it is known to hold, which `packed` counts in the bank
 * and `counts` leaves out. The arms of all cases follow each other in `moves` and in each world's row of `winners`, which is
 * -3 where the partner does not hold its cards.
 */
API int traded_rollouts(const int8_t *packed, int turn, int max_turns, const Counts *counts, Twister *random, int worlds,
                        const Island *island, const float *land, int p, int end, int pledges, const int32_t *pledged,
                        int cases, const Case *each, const int16_t *moves, const int32_t *starts, const uint8_t *closes,
                        int32_t *winners, float *features) {
    State known, world;
    Twister steals, dice;
    int32_t same[MOST_ARMS];
    int rows = 0;
    memcpy(&known.s, packed, sizeof known.s);
    known.turn = turn, known.max_turns = max_turns;
    for (int c = 0; c < cases; c++) if (each[c].arms > MOST_ARMS) return -1;
    for (int w = 0; w < worlds; w++) {
        deal(&known, counts, p, random, &steals, &world);
        seed_128(&dice, random);
        for (int k = 0; k < pledges; k++) {
            const int32_t *x = pledged + 3 * k;
            world.s.bank[x[1]] -= (int8_t)x[2], world.s.hand[x[0]][x[1]] += (int8_t)x[2];
        }
        for (int c = 0, arm = 0; c < cases; arm += each[c++].arms) {
            const Case *x = each + c;
            State after = world;
            if (x->partner >= 0) {
                int8_t *ours = after.s.hand[p], *theirs = after.s.hand[x->partner];
                if (theirs[x->t] < x->m) {
                    for (int j = 0; j < x->arms; j++) winners[arm + j] = -3;
                    continue;
                }
                ours[x->g] -= (int8_t)x->n, theirs[x->g] += (int8_t)x->n;
                ours[x->t] += (int8_t)x->m, theirs[x->t] -= (int8_t)x->m;
            }
            int seats = 0;
            while (seats < N && x->seats[seats] >= 0) seats++;
            Plan plan = {island, land, x->arms, x->player, end, seats, 0, moves, starts + arm, x->seats, closes + arm};
            rows += play_world(&after, &plan, &steals, &dice, 0, same, winners + arm, features + (size_t)INPUTS * rows);
        }
        for (int c = 0; c < cases; c++) winners += each[c].arms;
    }
    return rows;
}

/* ---- turn_plans._reach() ---- */
enum { MOST_NODES = 4096, SLOTS = 4 * MOST_NODES, DEEPEST = 4 };
typedef struct { State g; int16_t line[DEEPEST]; int size; } Node;

static int plannable(const Packed *s, int *out) { /* legal moves of a fixed plan, in the engine's order */
    int p = s->current, n = 0, edges[72], settlements, cities, roads = -1;
    const int8_t *hand = s->hand[p], *cards = s->cards[p], *fresh = s->bought;
    if (s->phase == FREEING) {
        n = road_moves(s, p, out);
        for (int i = 0; i < n; i++) out[i] += ROAD;
        return n;
    }
    count(s, p, &settlements, &cities);
    if (hand[0] && hand[1]) {
        roads = road_moves(s, p, edges);
        for (int i = 0; i < roads; i++) out[n++] = ROAD + edges[i];
        if (hand[2] && hand[3] && settlements < 5)
            for (int v = 0; v < 54; v++) if (touches(s, p, v) && vacant(s, v)) out[n++] = SETTLEMENT + v;
    }
    if (hand[4] >= 3 && hand[3] >= 2 && cities < 4)
        for (int v = 0; v < 54; v++) if (s->owners[v] == p && s->buildings[v] == 1) out[n++] = CITY + v;
    if (hand[2] && hand[3] && hand[4] && s->deck_size) out[n++] = BUY_DEV;
    for (int r = 0; r < 5; r++) {
        if (hand[r] < s->rates[p][r]) continue;
        for (int k = 0; k < 4; k++) if (s->bank[k + (k >= r)]) out[n++] = TRADE + 4 * r + k;
    }
    if (s->played) return n;
    if (cards[1] > fresh[1] && (roads < 0 ? road_moves(s, p, edges) : roads)) out[n++] = ROAD_BUILDING;
    if (cards[2] > fresh[2]) {
        int supply = 0;
        for (int r = 0; r < 5; r++) supply += s->bank[r];
        if (supply == 1) { for (int r = 0; r < 5; r++) if (s->bank[r]) out[n++] = SINGLE_PLENTY + r; }
        else for (int a = 0, i = PLENTY; a < 5; a++) for (int b = a; b < 5; b++, i++)
            if (s->bank[a] && s->bank[b] > (a == b)) out[n++] = i;
    }
    return n;
}
static int same_position(const Packed *a, const Packed *b, int p) { /* turn_plans.position */
    return SAME(owners) && SAME(buildings) && SAME(roads) && SAME(hand[p]) && a->deck_size == b->deck_size
        && a->played == b->played && a->free == b->free && a->phase == b->phase;
}
static uint32_t hash_position(const Packed *s, int p) {
    uint32_t h = 2166136261u;
    const int8_t *pieces = s->owners; /* owners, buildings and roads lie side by side */
    for (int i = 0; i < 54 + 54 + 72; i++) h = (h ^ (uint8_t)pieces[i]) * 16777619u;
    for (int r = 0; r < 5; r++) h = (h ^ (uint8_t)s->hand[p][r]) * 16777619u;
    h = (h ^ (uint8_t)s->deck_size) * 16777619u;
    h = (h ^ (uint8_t)(s->phase * 8 + s->free * 2 + s->played)) * 16777619u;
    return h ^ (h >> 15);
}

/* The shortest plan to each distinct position that p can reach this turn, breadth first, with the features of the position.
 *
 * With `random`, the hidden cards are dealt first. Without it, `packed` is a whole world. The first answer is the empty plan.
 * Returns how many there are, at most `limit`, or -1 if they do not fit in memory; then Python lists them.
 */
API int reach(const int8_t *packed, int turn, int max_turns, const Counts *counts, Twister *random, const Island *island,
              const float *land, int p, int limit, int depth, int16_t *lines, int32_t *sizes, float *features) {
    int16_t *slots = calloc(SLOTS, sizeof *slots); /* node index, 0 for empty; the root is never looked up */
    Node *nodes = malloc(MOST_NODES * sizeof *nodes);
    int moves[256], total = 1, found = 0, from = 0;
    if (!slots || !nodes || depth > DEEPEST) { found = -1; goto done; }
    memcpy(&nodes[0].g.s, packed, sizeof nodes[0].g.s);
    nodes[0].g.turn = turn, nodes[0].g.max_turns = max_turns, nodes[0].size = 0;
    if (random) {
        State known = nodes[0].g;
        Twister steals;
        deal(&known, counts, p, random, &steals, &nodes[0].g);
    }
    sizes[found] = 0;
    encode(&nodes[0].g, land, p, features);
    found++;
    for (int layer = 0; layer < depth; layer++) {
        int to = total;
        for (; from < to; from++) {
            if (nodes[from].g.s.phase == OVER) continue;
            int n = plannable(&nodes[from].g.s, moves);
            for (int i = 0; i < n; i++) {
                if (total == MOST_NODES) { found = -1; goto done; }
                Node *x = &nodes[total];
                *x = nodes[from];
                apply(&x->g, island, moves[i], 0, 0); /* No plannable move is random. */
                uint32_t at = hash_position(&x->g.s, p) % SLOTS;
                while (slots[at] && !same_position(&nodes[slots[at]].g.s, &x->g.s, p)) at = (at + 1) % SLOTS;
                if (slots[at]) continue;
                slots[at] = (int16_t)total++;
                x->line[x->size++] = (int16_t)moves[i];
                /* A free road that is still owed leaves the turn unfinished. */
                if (x->g.s.phase != OVER && x->g.s.phase != MAIN) continue;
                memcpy(lines + DEEPEST * found, x->line, sizeof x->line);
                sizes[found] = x->size;
                encode(&x->g, land, p, features + (size_t)INPUTS * found);
                if (++found >= limit) goto done;
            }
        }
    }
done:
    free(slots);
    free(nodes);
    return found;
}

/* ---- The value network ---- */
#define ROWS 6
#define WIDE 16

API int fast_net(void) { /* whether this computer has AVX2 and FMA, and Windows saves their registers */
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return 0;
    __cpuid(r, 1);
    if (!(r[2] & 1 << 12) || !(r[2] & 1 << 27) || (_xgetbv(0) & 6) != 6) return 0;
    __cpuidex(r, 7, 0);
    return r[1] >> 5 & 1;
}

static void add_scaled(float *y, const float *x, float a, int n) {
    __m256 s = _mm256_set1_ps(a);
    for (int i = 0; i < n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(s, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
}

static float total(__m256 v) {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_add_ss(x, _mm_movehdup_ps(x)));
}

static void normalize(const float *x, const float *weight, const float *bias, int n, float *out) {
    __m256 sum = _mm256_setzero_ps(), squares = sum;
    for (int i = 0; i < n; i += 8) sum = _mm256_add_ps(sum, _mm256_loadu_ps(x + i));
    __m256 mean = _mm256_set1_ps(total(sum) / n);
    for (int i = 0; i < n; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), mean);
        squares = _mm256_fmadd_ps(d, d, squares);
    }
    __m256 scale = _mm256_set1_ps(1 / sqrtf(total(squares) / n + 1e-5f));
    for (int i = 0; i < n; i += 8)
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), mean), scale),
                                                 _mm256_loadu_ps(weight + i), _mm256_loadu_ps(bias + i)));
}

/* y = x w + bias for ROWS rows at once, or y += when adding. w holds WIDE outputs together. Inputs that are zero in every row are skipped. */
static void layer(const float *w, const float *bias, int in, int out, const float *x, float *y, int add) {
    int used[1024], n = 0;
    for (int k = 0; k < in; k++) {
        int any = 0;
        for (int r = 0; r < ROWS; r++) any |= x[r * in + k] != 0;
        used[n] = k;
        n += any;
    }
    for (int o = 0; o < out; o += WIDE, w += (size_t)in * WIDE) {
        __m256 b0 = _mm256_loadu_ps(bias + o), b1 = _mm256_loadu_ps(bias + o + 8);
#define START(r) __m256 a##r = b0, c##r = b1; \
        if (add) a##r = _mm256_add_ps(a##r, _mm256_loadu_ps(y + r * out + o)), c##r = _mm256_add_ps(c##r, _mm256_loadu_ps(y + r * out + o + 8));
        START(0) START(1) START(2) START(3) START(4) START(5)
        for (int i = 0; i < n; i++) {
            const float *at = x + used[i], *from = w + (size_t)used[i] * WIDE;
            __m256 u = _mm256_loadu_ps(from), v = _mm256_loadu_ps(from + 8), s;
#define STEP(r) s = _mm256_broadcast_ss(at + r * in); a##r = _mm256_fmadd_ps(s, u, a##r); c##r = _mm256_fmadd_ps(s, v, c##r);
            STEP(0) STEP(1) STEP(2) STEP(3) STEP(4) STEP(5)
        }
#define END(r) _mm256_storeu_ps(y + r * out + o, a##r); _mm256_storeu_ps(y + r * out + o + 8, c##r);
        END(0) END(1) END(2) END(3) END(4) END(5)
    }
}

/* rollout._value(_trunk()) for n positions of one island. net is native.Net's packed copy, work has room for ROWS * (2 * hidden + middle). */
API void net_values(const float *net, int inputs, int hidden, int middle, int blocks, const float *x, int n, float *out, float *work) {
    const float *first = net, *bias = first + (size_t)inputs * hidden, *production = bias + hidden, *rest = production + 20 * (size_t)hidden;
    float *h = work, *z = h + ROWS * (size_t)hidden, *m = z + ROWS * (size_t)hidden, start[1024];
    memcpy(start, bias, hidden * sizeof *start);
    for (int k = 0; k < inputs; k++) if (x[k] != 0) add_scaled(start, first + (size_t)k * hidden, x[k], hidden);
    for (int at = 0; at < n; at += ROWS) {
        int rows = n - at < ROWS ? n - at : ROWS;
        for (int r = 0; r < ROWS; r++) {
            float *to = h + r * hidden, income[20] = {0};
            if (r >= rows) { /* The kernel always takes ROWS rows. */
                memcpy(to, h, hidden * sizeof *to);
                continue;
            }
            const float *row = x + (size_t)(at + r) * inputs, *vertex = row + 19 * 9;
            memcpy(to, start, hidden * sizeof *to);
            for (int k = 0; k + 8 <= inputs; k += 8) {
                __m256 same = _mm256_cmp_ps(_mm256_loadu_ps(row + k), _mm256_loadu_ps(x + k), _CMP_NEQ_UQ);
                for (int bits = _mm256_movemask_ps(same), i = 0; bits; bits >>= 1, i++)
                    if (bits & 1) add_scaled(to, first + (size_t)(k + i) * hidden, row[k + i] - x[k + i], hidden);
            }
            for (int k = inputs & ~7; k < inputs; k++)
                if (row[k] != x[k]) add_scaled(to, first + (size_t)k * hidden, row[k] - x[k], hidden);
            for (int v = 0; v < 54; v++, vertex += 21)
                for (int p = 0; p < 4; p++) {
                    float level = vertex[p] + 2 * vertex[p + 4];
                    if (level != 0) for (int k = 0; k < 5; k++) income[p * 5 + k] += level * vertex[16 + k];
                }
            for (int k = 0; k < 20; k++) if (income[k] != 0) add_scaled(to, production + (size_t)k * hidden, income[k], hidden);
        }
        const float *w = rest;
        for (int b = 0; b < blocks; b++) {
            const float *scale = w, *shift = scale + hidden, *down = shift + hidden, *down_bias = down + (size_t)hidden * middle;
            const float *up = down_bias + middle, *up_bias = up + (size_t)hidden * middle;
            for (int r = 0; r < ROWS; r++) normalize(h + r * hidden, scale, shift, hidden, z + r * hidden);
            layer(down, down_bias, hidden, middle, z, m, 0);
            for (int i = 0; i < ROWS * middle; i += 8) _mm256_storeu_ps(m + i, _mm256_max_ps(_mm256_loadu_ps(m + i), _mm256_setzero_ps()));
            layer(up, up_bias, middle, hidden, m, h, 1);
            w = up_bias + hidden;
        }
        for (int r = 0; r < rows; r++) {
            __m256 sum = _mm256_setzero_ps();
            normalize(h + r * hidden, w, w + hidden, hidden, z);
            for (int i = 0; i < hidden; i += 8) sum = _mm256_fmadd_ps(_mm256_loadu_ps(z + i), _mm256_loadu_ps(w + 2 * hidden + i), sum);
            out[at + r] = 1 / (1 + expf(-(total(sum) + w[3 * hidden])));
        }
    }
}
