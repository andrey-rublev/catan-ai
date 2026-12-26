package rivals;

import java.util.*;
import soc.baseclient.ServerConnectInfo;
import soc.game.*;
import soc.message.SOCMessage;
import soc.robot.*;
import soc.server.SOCServer;
import soc.util.*;

/**
 * Robot-only JSettlers games with three of its SMART robots and one seat played by our AI. Needs the JSettlers 2.6.10 jar
 * (github.com/jdmonin/JSettlers2, GPL-3.0), which is not part of this repository. Everything runs inside this one program, without
 * the network. At our seat's decisions the referee's own game is read under its lock and written as one JSON line starting with
 * "@ask"; one line comes back with the move. Rivals' cards are never written, only how many they hold.
 *
 *   java -cp jsettlers.jar;classes rivals.RivalServer GAMES
 */
public class RivalServer {
    static SOCServer server;
    static final Scanner in = new Scanner(System.in);

    public static void main(String[] args) throws Exception {
        Properties p = new Properties();
        p.setProperty("jsettlers.startrobots", "4");  // the fewest it accepts; three play in each game
        p.setProperty("jsettlers.bots.start3p", "1,rivals.RivalServer$Client");
        p.setProperty("jsettlers.bots.percent3p", "25");
        p.setProperty("jsettlers.bots.botgames.total", args[0]);
        p.setProperty("jsettlers.bots.botgames.parallel", "1");
        p.setProperty("jsettlers.bots.fast_pause_percent", "1");
        p.setProperty("jsettlers.gameopt.NT", "y");  // no trading between players
        SOCServer.ROBOT_PARAMS_DEFAULT = SOCServer.ROBOT_PARAMS_SMARTER;  // it would make one of the four a weaker FAST robot
        SOCServer.ROBOT_FORCE_ENDTURN_SECONDS = 120;
        server = new SOCServer("rivals", p) {
            @Override public void destroyGame(String name) {  // the players are gone right after this
                SOCGame g = getGame(name);
                if (g != null && g.getGameState() == SOCGame.OVER) Brain.say("@over " + Brain.result(g, g.getPlayer("extrabot 1")));
                super.destroyGame(name);
            }
        };
        server.start();
    }

    public static class Client extends SOCRobotClient {
        public Client(ServerConnectInfo s, String name, String password) {
            super(s, name, password);
            rbclass = Client.class.getName();
        }
        @Override protected SOCFeatureSet buildClientFeats() { return new SOCFeatureSet(false, false); }
        @Override public SOCRobotBrain createBrain(SOCRobotParameters params, SOCGame game, CappedQueue<SOCMessage> queue) {
            return new Brain(this, params, game, queue);
        }
    }

    static class Brain extends SOCRobotBrain {
        final CappedQueue<SOCMessage> queue;
        volatile boolean stop;
        int rolledTurn = -1, victim = -1, monopoly;
        SOCResourceSet plenty;

        Brain(SOCRobotClient c, SOCRobotParameters r, SOCGame g, CappedQueue<SOCMessage> q) { super(c, r, g, q); queue = q; }
        @Override public void kill() { stop = true; super.kill(); }

        @Override public void run() {
            SOCGame g = null;
            SOCPlayer me = null;
            String before = null;
            long sent = 0;
            try {
                while (true) {
                    while (!queue.empty()) queue.get();
                    if (g == null) g = server.getGame(game.getName());
                    if (g != null && me == null && g.getGameState() >= SOCGame.START1A) me = g.getPlayer(client.getNickname());
                    if (me == null) { if (stop) return; Thread.sleep(2); continue; }
                    String ask = null;
                    g.takeMonitor();
                    try {
                        if (g.getGameState() >= SOCGame.OVER) return;  // reported by the server above
                        if (stop) { say("@fail stopped in state " + g.getGameState()); return; }
                        if (before != null && before.equals(mark(g, me))) {
                            if (System.currentTimeMillis() - sent > 20000) { say("@fail refused in state " + g.getGameState()); return; }
                        } else {
                            before = null;
                            if (ours(g, me)) { ask = describe(g, me); before = mark(g, me); }
                        }
                    } finally { g.releaseMonitor(); }
                    if (ask == null) { Thread.sleep(1); continue; }
                    if (!follow(g)) {
                        say("@ask " + ask);
                        send(g, me, in.nextLine().trim().split(" "));
                    }
                    sent = System.currentTimeMillis();
                }
            } catch (Throwable e) { e.printStackTrace(); say("@fail " + e); }
        }

        static boolean ours(SOCGame g, SOCPlayer me) {
            int s = g.getGameState();
            if (s == SOCGame.WAITING_FOR_DISCARDS) return me.getNeedToDiscard();
            return s >= SOCGame.START1A && g.getCurrentPlayerNumber() == me.getPlayerNumber();
        }

        /** The second half of a move that this game splits in two. */
        boolean follow(SOCGame g) {
            switch (g.getGameState()) {
            case SOCGame.WAITING_FOR_ROB_CHOOSE_PLAYER: client.choosePlayer(game, victim); return true;
            case SOCGame.WAITING_FOR_MONOPOLY: client.pickResourceType(game, monopoly); return true;
            case SOCGame.WAITING_FOR_DISCOVERY: client.pickResources(game, plenty); return true;
            default: return false;
            }
        }

        // Moves go out with the robot's own copy of the game, which knows that the server is a local one.
        void send(SOCGame g, SOCPlayer me, String[] m) {
            int[] a = new int[m.length];
            for (int i = 1; i < m.length; i++) a[i] = Integer.parseInt(m[i]);
            switch (m[0]) {
            case "roll": rolledTurn = g.getTurnCount(); client.rollDice(game); break;
            case "end": client.endTurn(game); break;
            case "buy": client.buyDevCard(game); break;
            case "knight": client.playDevCard(game, SOCDevCardConstants.KNIGHT); break;
            case "roads": client.playDevCard(game, SOCDevCardConstants.ROADS); break;
            case "monopoly": monopoly = a[1]; client.playDevCard(game, SOCDevCardConstants.MONO); break;
            case "plenty": plenty = set(a); client.playDevCard(game, SOCDevCardConstants.DISC); break;
            case "road": client.putPiece(game, new SOCRoad(me, a[1], g.getBoard())); break;
            case "settlement": client.putPiece(game, new SOCSettlement(me, a[1], g.getBoard())); break;
            case "city": client.putPiece(game, new SOCCity(me, a[1], g.getBoard())); break;
            case "norail": client.cancelBuildRequest(game, SOCPlayingPiece.ROAD); break;
            case "discard": client.discard(game, set(a)); break;
            case "robber": victim = a[2]; client.moveRobber(game, me, a[1]); break;
            case "trade": {
                SOCResourceSet give = new SOCResourceSet(), get = new SOCResourceSet();
                give.add(a[1], a[2]);
                get.add(1, a[3]);
                client.bankTrade(game, give, get);
                break; }
            default: throw new IllegalArgumentException(String.join(" ", m));
            }
        }

        /** Counts of clay, ore, sheep, wheat and wood, their order. */
        static SOCResourceSet set(int[] a) { return new SOCResourceSet(a[1], a[2], a[3], a[4], a[5], 0); }

        static String mark(SOCGame g, SOCPlayer me) {
            SOCInventory v = me.getInventory();
            return g.getGameState() + " " + g.getCurrentPlayerNumber() + " " + g.getTurnCount() + " " + me.getResources() + " "
                + v.getTotal() + " " + me.hasPlayedDevCard() + " " + me.getNeedToDiscard() + " " + me.getPieces().size() + " "
                + g.getBoard().getRobberHex();
        }

        static String result(SOCGame g, SOCPlayer me) {
            List<Integer> points = new ArrayList<>(), knights = new ArrayList<>();
            for (int i = 0; i < 4; i++) {
                points.add(g.getPlayer(i).getTotalVP());
                knights.add(g.getPlayer(i).getNumKnights());
            }
            SOCPlayer w = g.getPlayerWithWin();
            return String.format("{\"us\":%d,\"first\":%d,\"winner\":%d,\"turns\":%d,\"points\":%s,\"knights\":%s}", me.getPlayerNumber(),
                g.getFirstPlayer(), w == null ? -1 : w.getPlayerNumber(), g.getTurnCount(), points, knights);
        }

        static List<Integer> hand(SOCPlayer p) {
            List<Integer> out = new ArrayList<>();
            for (int r = 1; r <= 5; r++) out.add(p.getResources().getAmount(r));
            return out;
        }

        String describe(SOCGame g, SOCPlayer me) {
            SOCBoard b = g.getBoard();
            List<Object> hexes = new ArrayList<>(), ports = new ArrayList<>(), players = new ArrayList<>(), roads = new ArrayList<>(),
                sites = new ArrayList<>();
            Map<Integer, List<Integer>> edges = new TreeMap<>();
            TreeSet<Integer> nodes = new TreeSet<>();
            for (int h : b.getLandHexCoords()) {
                int[] around = b.getAdjacentNodesToHex_arr(h);
                hexes.add(Arrays.asList(h, b.getHexTypeFromCoord(h), b.getNumberOnHexFromCoord(h), Arrays.toString(around)));
                for (int i = 0; i < 6; i++) {
                    nodes.add(around[i]);
                    int e = b.getEdgeBetweenAdjacentNodes(around[i], around[(i + 1) % 6]);
                    edges.put(e, Arrays.asList(e, around[i], around[(i + 1) % 6]));
                }
            }
            for (int n : nodes) {
                if (b.getPortTypeFromNodeCoord(n) >= 0) ports.add(Arrays.asList(n, b.getPortTypeFromNodeCoord(n)));
                if (me.canPlaceSettlement(n)) sites.add(n);
            }
            for (int e : edges.keySet()) if (me.isPotentialRoad(e)) roads.add(e);
            int[] held = new int[5];
            for (int i = 0; i < 4; i++) {
                SOCPlayer p = g.getPlayer(i);
                List<Integer> pr = new ArrayList<>(), ps = new ArrayList<>(), pc = new ArrayList<>(), h = hand(p);
                for (SOCRoutePiece x : p.getRoadsAndShips()) pr.add(x.getCoordinates());
                for (SOCSettlement x : p.getSettlements()) ps.add(x.getCoordinates());
                for (SOCCity x : p.getCities()) pc.add(x.getCoordinates());
                for (int r = 0; r < 5; r++) held[r] += h.get(r);
                players.add(String.format("{\"cards\":%d,\"dev\":%d,\"knights\":%d,\"length\":%d,\"roads\":%s,\"settlements\":%s,"
                    + "\"cities\":%s,\"discard\":%b}", p.getResources().getTotal(), p.getInventory().getTotal(), p.getNumKnights(),
                    p.getLongestRoadLength(), pr, ps, pc, p.getNeedToDiscard()));
            }
            SOCInventory v = me.getInventory();
            List<Integer> dev = new ArrayList<>(), fresh = new ArrayList<>();
            for (int t : new int[] {SOCDevCardConstants.KNIGHT, SOCDevCardConstants.ROADS, SOCDevCardConstants.DISC,
                                    SOCDevCardConstants.MONO}) {
                dev.add(v.getAmount(t));
                fresh.add(v.getAmount(SOCInventory.NEW, t));
            }
            dev.add(v.getNumVPItems());
            SOCPlayer lr = g.getPlayerWithLongestRoad(), la = g.getPlayerWithLargestArmy();
            return String.format("{\"us\":%d,\"first\":%d,\"current\":%d,\"state\":%d,\"turn\":%d,\"rolled\":%b,\"robber\":%d,"
                + "\"hexes\":%s,\"edges\":%s,\"ports\":%s,\"players\":%s,\"hand\":%s,\"held\":%s,\"dev\":%s,\"fresh\":%s,\"deck\":%d,"
                + "\"played\":%b,\"longest\":%d,\"largest\":%d,\"last\":%d,\"road_sites\":%s,\"sites\":%s}",
                me.getPlayerNumber(), g.getFirstPlayer(), g.getCurrentPlayerNumber(), g.getGameState(), g.getTurnCount(),
                rolledTurn == g.getTurnCount(), b.getRobberHex(), hexes, edges.values(), ports, players, hand(me),
                Arrays.toString(held), dev, fresh, g.getNumDevCards(), me.hasPlayedDevCard(), lr == null ? -1 : lr.getPlayerNumber(),
                la == null ? -1 : la.getPlayerNumber(), me.getLastSettlementCoord(), roads, sites);
        }

        static void say(String s) { synchronized (System.out) { System.out.println(s); System.out.flush(); } }
    }
}
