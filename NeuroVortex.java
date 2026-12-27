package stelo;

import robocode.*;
import robocode.util.Utils;

import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.geom.Arc2D;
import java.awt.geom.Ellipse2D;
import java.awt.geom.Line2D;
import java.awt.geom.Point2D;
import java.awt.geom.Rectangle2D;
import java.util.*;

/**
 * NeuroVortex - Single-File Competitive 1v1 & Melee Robocode AI Bot
 *
 * AI & Combat Architecture:
 *  - 23-Dimensional Temporal, Spatial & Sequential Feature Extractor (distance, bullet flight
 *    time, lateral/advancing velocity, speed acceleration, previous speed, turn rate, forward &
 *    reverse orbital wall distances, direct wall proximity, time since velocity/direction/decel
 *    changes, displacement over 5/10/20/40 ticks, relative energy, bullet power / crowd density,
 *    heading-to-bearing trig terms, and sequential last-shot context).
 *  - Foundation-Model Online Neural Backbone (Online Z-Norm -> SiLU -> Pre-RMSNorm -> SwiGLU
 *    Gated Residual Block -> 47-bin Softmax, trained via Decoupled AdamW with warmup and
 *    Prioritized Experience Replay [PER]).
 *  - 1v1 Engine (DuelEngine):
 *      * 4-Expert Online Hedge Mixture-of-Experts (MoE) Gun: Dual-Scale SwiGLU-NN, Multi-Tree
 *        Weighted-Manhattan k-NN Sweep-Line, Iterative Circular/Linear Predictor, and 64-Tick
 *        Wall-Aware Play-It-Forward Pattern Matcher, plus Active Bullet Shadowing and
 *        Analytical Lagrange Expected-Value Bullet Power Selection.
 *      * 3-Wave GoTo PathSurfer with 151-bin Multi-Model Surfing Ensemble (SwiGLU-NN + k-NN +
 *        Dual-Window Flattener + Signed-Offset Spinner Model) and Dynamic Stealth Wall-Masked
 *        Surfing against strong wave surfers.
 *      * Trial-and-Stop-on-Hit Bullet Shielder (DuelShielder) for predictable early-match guns,
 *        plus Energy-Gated Anti-Bullet-Shielding (minimum power when ahead in energy, angular
 *        noise distraction when behind).
 *  - Melee Engine:
 *      * Multi-Target Area-Targeting Gun: 12-dim reflection-invariant 2D L2-KDTree DC-PIF
 *        with recency-weighted Top-11 adaptive Gaussian kernel, refined by SwiGLU-NN, driving a
 *        Dual-Layer Soft-Envelope Angular Sweep-Line (exact +/-18px hitboxes + +/-54px PIF
 *        cluster overlap + backstop firing-corridor density + 2D spatial cluster density +
 *        per-target hit-rate & kill-steal weighting + 3-tick pre-fire sector lock).
 *      * 2-Depth Wave-Driven Branch-and-Bound Perimeter & Corner Surfer: exact single-tick wave
 *        crossing, Depth-2 simultaneous ghost waves, bot-body human-shield & bullet shadows,
 *        cross-bot gun learning, Anti-PIF flattener, smooth 1/d^2.5 anti-crowding with open-
 *        corner & continuous 3-bot triangle positioning, and zero-wall-hit pre+post-turn GoTo.
 *      * Seamless Melee-to-1v1 Endgame Handoff directly into per-opponent DuelEngine.
 *  - Radar: 1v1 tight infinity width-lock & Melee oldest-scanned / minimal-arc sweep.
 *  - Debug Graphics (onPaint): live neural danger heatmap arcs, simulated surfing paths, 47-bin
 *    GF histograms, 2D DC-PIF intercept cloud, Area-Targeting cluster halo, and telemetry HUD.
 */
public class NeuroVortex extends AdvancedRobot {

    // =========================================================================
    // CONSTANTS
    // =========================================================================
    private static final int NUM_FEATURES = 23;
    private static final int NUM_BINS = 47;
    private static final int MID_BIN = NUM_BINS / 2;
    private static final double WALL_MARGIN = 18.0;
    private static final double WALL_STICK = 155.0;
    private static final int HISTORY_SIZE = 64;

    // =========================================================================
    // PERSISTENT (CROSS-ROUND) AI STATE
    // =========================================================================
    private static Map<String, EnemyModel> enemyModels = new HashMap<>();
    private static ResidualMLP globalMeleeNN = null;
    private static MeleePifGun selfMeleePif = null;
    private static DuelEngine.DuelPaths sharedDuelPaths = null;
    private static DuelEngine duelEngine = null;
    private static final Map<String, DuelEngine> meleeEndgameDuels = new HashMap<>();
    private static int totalRoundsPlayed = 0;

    // =========================================================================
    // PER-ROUND TRANSIENT STATE
    // =========================================================================
    private boolean useDuelMode = false;
    private DuelEngine activeDuel = null;
    private double bfWidth;
    private double bfHeight;
    private Rectangle2D.Double fieldRect;

    private final Map<String, EnemyState> enemies = new HashMap<>();
    private final List<EnemyWave> enemyWaves = new ArrayList<>();
    private final List<EnemyWave> virtualSurfWaves = new ArrayList<>();
    private final List<GunWave> gunWaves = new ArrayList<>();
    private double roundMyDmg = 0.0;
    private double roundEnemyDmg = 0.0;
    private double locked1v1Power = -1.0;
    private boolean hasLockedAim = false;
    private long lockedAimTime = -100;
    private double lockedAimBearing = 0.0;
    private double lockedMeaFwd = 0.5, lockedMeaRev = 0.5;
    private final double[] lockedVgBearings = new double[EnemyModel.NUM_GUNS];
    private GunPrediction lockedPred = null;
    private double plannedTurnRad = 0.0;
    private double plannedMaxVel = 8.0;
    private double plannedMoveDir = 1.0;
    private double myNextX = 0.0, myNextY = 0.0;
    private long lastRealShotTime = -100;
    private int last1v1SurfOpt = 0;
    private EnemyWave lastPlannedWave1 = null;
    private double lastPlannedWave1EndX = 0.0, lastPlannedWave1EndY = 0.0;
    private double lastPlannedWave1MinGF = 0.0, lastPlannedWave1MaxGF = 0.0;
    // Cross-round symbolic APM (Anti-Pattern-Matcher) tape of OUR OWN movement (1v1 APM)
    private static final PatternMatcher mySelfApmTape = new PatternMatcher();

    // Self history ring buffer for 23-dim feature extraction (used by Surfing AI)
    private final StateRingBuffer myHistory = new StateRingBuffer(HISTORY_SIZE);
    private double myLastEnergy = 100.0;
    private double myPrevVelocity = 0.0;
    private double myPrevHeading = 0.0;
    private int myLastOrbitDir = 1;

    // Radar state
    private double radarDir = 1.0;
    private String primaryTargetName = null;
    private boolean hasMeleeLock = false;
    private long meleeLockTime = -100;
    private double meleeLockAngle = 0.0;
    private double meleeLockPower = 2.0;
    private String meleeLockTargetName = null;

    // Movement & Melee MRM state
    private Point2D.Double mrmTarget = null;
    private long mrmLastPickTime = -100;
    private Point2D.Double cachedRandCand = null;
    private long cachedRandTime = -100;
    private final List<MrmPoint> lastMrmCandidates = new ArrayList<>();

    // Debug visualization state
    private List<Point2D.Double> debugPathCW = new ArrayList<>();
    private List<Point2D.Double> debugPathCCW = new ArrayList<>();
    private List<Point2D.Double> debugPathStop = new ArrayList<>();
    private List<Point2D.Double> debugPathBest = new ArrayList<>();
    private final List<double[]> debugMeleePifPoints = new ArrayList<>(); // {x, y, normW}
    private int debugChosenBranch = 0; // -1=CCW, 0=STOP, 1=CW, 2=GoTo
    private double[] debugLastGunProbs = new double[NUM_BINS];
    private double[] debugLastGunFeatures = new double[NUM_FEATURES];
    private double debugLastAimAngle = 0.0;
    private double debugLastPower = 2.0;
    private double debugLastMeaFwd = 0.5;
    private double debugLastMeaRev = 0.5;
    private String debugActiveGunName = "NN+DC";
    private Point2D.Double debugTargetPos = null;
    private double debugClusterX = 0.0, debugClusterY = 0.0, debugClusterDensity = 0.0;

    // =========================================================================
    // MAIN LOOP
    // =========================================================================
    @Override
    public void run() {
        if (getRoundNum() == 0) {
            enemyModels.clear();
            meleeEndgameDuels.clear();
            duelEngine = null;
            if (sharedDuelPaths == null) {
                sharedDuelPaths = new DuelEngine.DuelPaths();
            }
            globalMeleeNN = new ResidualMLP(NUM_FEATURES, 36, 24, NUM_BINS, 0.0085, 0.85, 1.5e-4, 987654321L);
            selfMeleePif = new MeleePifGun();
            totalRoundsPlayed = 0;
            mySelfApmTape.clear();
        }
        if (sharedDuelPaths == null) {
            sharedDuelPaths = new DuelEngine.DuelPaths();
        }
        if (globalMeleeNN == null) {
            globalMeleeNN = new ResidualMLP(NUM_FEATURES, 36, 24, NUM_BINS, 0.0085, 0.85, 1.5e-4, 987654321L);
        }
        if (selfMeleePif == null) {
            selfMeleePif = new MeleePifGun();
        }
        totalRoundsPlayed++;

        bfWidth = getBattleFieldWidth();
        bfHeight = getBattleFieldHeight();
        fieldRect = new Rectangle2D.Double(
                WALL_MARGIN, WALL_MARGIN,
                bfWidth - 2.0 * WALL_MARGIN, bfHeight - 2.0 * WALL_MARGIN
        );

        setAdjustGunForRobotTurn(true);
        setAdjustRadarForGunTurn(true);
        setAdjustRadarForRobotTurn(true);

        // Futuristic cyber-neural color palette
        setColors(
                new Color(18, 24, 48),   // Body: deep midnight navy
                new Color(0, 210, 255),  // Gun: electric cyan
                new Color(255, 70, 150), // Radar: neon magenta
                new Color(0, 255, 190),  // Bullet: cyber mint
                new Color(90, 180, 255)  // Scan arc: soft sky blue
        );

        // Dedicated 1v1 Neuro-Sweep + 3-Wave GoTo PathSurfer Engine (also seamlessly activated on Melee 1v1 endgame!)
        useDuelMode = (getOthers() <= 1);
        activeDuel = null;
        if (useDuelMode) {
            if (duelEngine == null) {
                duelEngine = new DuelEngine(this, sharedDuelPaths);
            }
            activeDuel = duelEngine;
            activeDuel.onRoundStart(this);
            while (true) {
                activeDuel.doTurn(this);
                execute();
            }
        }

        myLastEnergy = getEnergy();
        myPrevVelocity = getVelocity();
        myPrevHeading = getHeadingRadians();
        mrmTarget = new Point2D.Double(getX(), getY());

        // Initial radar sweep
        setTurnRadarRightRadians(Double.POSITIVE_INFINITY);

        while (true) {
            // Seamless Melee -> 1v1 Endgame Handoff: the instant 1 opponent remains, deploy per-opponent DuelEngine!
            if (getOthers() == 1) {
                EnemyState lastAlive = null;
                for (EnemyState st : enemies.values()) {
                    if (st.alive) {
                        lastAlive = st;
                        break;
                    }
                }
                if (lastAlive != null) {
                    DuelEngine eng = meleeEndgameDuels.computeIfAbsent(
                            lastAlive.name, k -> new DuelEngine(this, sharedDuelPaths));
                    EnemyModel lastModel = enemyModels.get(lastAlive.name);
                    eng.onMidRoundStart(this, lastAlive, lastModel, myHistory, enemyWaves);
                    activeDuel = eng;
                    useDuelMode = true;
                    setMaxVelocity(8.0);
                    while (true) {
                        activeDuel.doTurn(this);
                        execute();
                    }
                }
            }

            long time = getTime();
            recordSelfState(time);
            updateEnemyWaves(time);
            updateGunWaves(time);

            EnemyState target = selectTarget(time);
            if (getOthers() <= 1 || primaryTargetName == null || !enemies.containsKey(primaryTargetName) || !enemies.get(primaryTargetName).alive) {
                primaryTargetName = (target != null) ? target.name : null;
            }
            EnemyState radarTarget = (primaryTargetName != null && enemies.containsKey(primaryTargetName) && enemies.get(primaryTargetName).alive)
                    ? enemies.get(primaryTargetName) : target;

            updateRadar(time, radarTarget);
            updateMovement(time, target);
            predictNextSelfPos();
            updateGun(time, target);

            myLastEnergy = getEnergy();
            myPrevVelocity = getVelocity();
            myPrevHeading = getHeadingRadians();

            execute();
        }
    }

    // =========================================================================
    // SELF HISTORY RECORDING
    // =========================================================================
    private void recordSelfState(long time) {
        double x = getX();
        double y = getY();
        double h = getHeadingRadians();
        double v = getVelocity();
        double dH = Utils.normalRelativeAngle(h - myPrevHeading);
        double accel = v - myPrevVelocity;

        EnemyState ref = getClosestEnemy(x, y);
        double latVel = 0.0;
        double advVel = 0.0;
        if (ref != null) {
            double absBearing = absoluteBearing(ref.x, ref.y, x, y);
            latVel = v * Math.sin(h - absBearing);
            advVel = -v * Math.cos(h - absBearing);
            if (Math.abs(latVel) > 0.25) {
                myLastOrbitDir = (latVel >= 0) ? 1 : -1;
            }
        }
        myHistory.push(time, x, y, h, v, accel, dH, latVel, advVel, myLastOrbitDir);
        if (getOthers() <= 1) {
            double minW = Math.min(Math.min(x - WALL_MARGIN, bfWidth - WALL_MARGIN - x),
                    Math.min(y - WALL_MARGIN, bfHeight - WALL_MARGIN - y));
            mySelfApmTape.record(v, dH, clamp(minW / 200.0, 0.0, 1.0), time > 1);
        } else if (selfMeleePif != null) {
            // Feed our OWN Melee trajectory into selfMeleePif so our wave surfer anticipates Top-10 2D-PIF guns!
            int myMoveDir = (Math.abs(v) > 0.2) ? (v >= 0.0 ? 1 : -1) : ((myLastOrbitDir != 0) ? myLastOrbitDir : 1);
            double moveH = (myMoveDir >= 0) ? h : Utils.normalAbsoluteAngle(h + Math.PI);
            double nearestD = 1200.0;
            double nearestX = bfWidth * 0.5, nearestY = bfHeight * 0.5;
            for (EnemyState o : enemies.values()) {
                if (!o.alive) continue;
                double dO = Point2D.distance(x, y, o.x, o.y);
                if (dO < nearestD) {
                    nearestD = dO;
                    nearestX = o.x;
                    nearestY = o.y;
                }
            }
            double relN = Utils.normalRelativeAngle(absoluteBearing(x, y, nearestX, nearestY) - moveH);
            int neighborSide = (relN >= 0.0) ? 1 : -1;
            double fwdWallD = rayDistToWall(x, y, moveH);
            double leftWallD = rayDistToWall(x, y, Utils.normalAbsoluteAngle(moveH - Math.PI * 0.5));
            double rightWallD = rayDistToWall(x, y, Utils.normalAbsoluteAngle(moveH + Math.PI * 0.5));
            double nearSideWall = (neighborSide > 0) ? rightWallD : leftWallD;
            double farSideWall = (neighborSide > 0) ? leftWallD : rightWallD;
            int tVelChg = myHistory.ticksSinceVelocityChange(0);
            int tDirChg = myHistory.ticksSinceDirectionChange(0);
            double d10 = myHistory.distanceTraveled(0, 10);
            double d20 = myHistory.distanceTraveled(0, 20);
            double[] myFeats = new double[]{
                    (8.0 + v * myMoveDir) * 0.377,
                    (2.0 + accel * myMoveDir) * 1.126,
                    (dH * neighborSide + 0.1745) * 13.815,
                    (1.0 / (1.0 + tVelChg / 14.0)) * 4.50,
                    (1.0 / (1.0 + fwdWallD / 200.0)) * 6.10,
                    (1.0 / (1.0 + tDirChg / 10.0)) * 2.57,
                    (1.0 / (1.0 + nearestD / 200.0)) * 7.23,
                    (d10 / 80.0) * 3.0,
                    (d20 / 160.0) * 2.5,
                    (1.0 / (1.0 + nearSideWall / 200.0)) * 4.8,
                    (1.0 / (1.0 + farSideWall / 200.0)) * 4.8,
                    clamp(getOthers() / 10.0, 0.0, 1.0) * 3.0
            };
            double[] myCoreFeats = new double[]{
                    (8.0 + v * myMoveDir) * 0.377,
                    (2.0 + accel * myMoveDir) * 1.126,
                    (dH * neighborSide + 0.1745) * 13.815,
                    (1.0 / (1.0 + fwdWallD / 200.0)) * 6.10,
                    (1.0 / (1.0 + nearestD / 200.0)) * 7.23,
                    (1.0 / (1.0 + nearSideWall / 200.0)) * 4.8
            };
            selfMeleePif.record(getRoundNum(), time, x, y, moveH, v, dH, myMoveDir, neighborSide, myFeats, myCoreFeats);
        }
    }

    // =========================================================================
    // EVENTS
    // =========================================================================
    @Override
    public void onScannedRobot(ScannedRobotEvent e) {
        if (useDuelMode && activeDuel != null) {
            activeDuel.onScannedRobot(e);
            return;
        }
        long time = getTime();
        String name = e.getName();

        double myX = getX();
        double myY = getY();
        double absBearing = getHeadingRadians() + e.getBearingRadians();
        double dist = e.getDistance();
        double ex = myX + Math.sin(absBearing) * dist;
        double ey = myY + Math.cos(absBearing) * dist;
        double eHeading = e.getHeadingRadians();
        double eVel = e.getVelocity();
        double eEnergy = e.getEnergy();

        EnemyModel model = enemyModels.computeIfAbsent(name, EnemyModel::new);
        EnemyState st = enemies.get(name);
        if (st == null) {
            st = new EnemyState(name);
            enemies.put(name, st);
        }

        // Compute enemy fire detection via energy drop BEFORE overwriting energy
        double prevGunHeat = st.estGunHeat;
        long dtScan = (st.lastScanTime >= 0) ? Math.max(1, time - st.lastScanTime) : 1;
        if (st.lastScanTime >= 0) {
            st.estGunHeat = Math.max(0.0, st.estGunHeat - 0.1 * dtScan);
        } else {
            st.estGunHeat = Math.max(0.0, 3.0 - 0.1 * time);
            prevGunHeat = st.estGunHeat;
        }
        boolean isMeleeNow = getOthers() > 1;
        boolean enemyFiredThisTick = false;
        long maxWaveDt = isMeleeNow ? 14 : 6;
        if (st.lastScanTime >= 0 && dtScan <= maxWaveDt) {
            double rawDrop = st.energy - eEnergy + st.pendingEnergyGain - st.pendingEnergyLoss;
            double wallHitLoss = 0.0;
            boolean nearWall = (ex <= 20.5 || ex >= bfWidth - 20.5 || ey <= 20.5 || ey >= bfHeight - 20.5);
            if (nearWall && Math.abs(eVel) < 0.01 && Math.abs(st.velocity) > 1.0) {
                double prevV = Math.abs(st.velocity);
                double moveDist = Math.hypot(ex - st.x, ey - st.y);
                double vMin = Math.max(moveDist, Math.max(0.0, prevV - 2.0));
                double vMax = Math.min(8.0, prevV + 1.0);
                double minWallLoss = Math.max(0.0, vMin * 0.5 - 1.0);
                double maxWallLoss = Math.max(0.0, vMax * 0.5 - 1.0);
                double predWallLoss = Math.max(0.0, prevV * 0.5 - 1.0);
                if (rawDrop - predWallLoss > 3.0001 && rawDrop - maxWallLoss <= 3.0001) {
                    wallHitLoss = Math.min(maxWallLoss, Math.max(predWallLoss, rawDrop - 3.0));
                } else if (rawDrop > maxWallLoss + 1e-4 && rawDrop - predWallLoss <= 0.09) {
                    wallHitLoss = minWallLoss;
                } else {
                    wallHitLoss = predWallLoss;
                }
            }
            double energyDrop = rawDrop - wallHitLoss;
            boolean gunCouldFire = (!isMeleeNow) || (prevGunHeat <= 0.1 * dtScan + 0.25);
            if (isMeleeNow && rawDrop > 0.09) {
                // Simultaneous Hit + Fire Detection & Cross-Bot Gun Learning!
                EnemyWave bestOverlap = null;
                double bestOvErr = Double.POSITIVE_INFINITY;
                for (EnemyWave ew : enemyWaves) {
                    if (!ew.isMeleeWave || ew.ownerName.equals(st.name)) continue;
                    double dFromShooter = Point2D.distance(ew.fireX, ew.fireY, ex, ey);
                    double waveR = (time - ew.fireTime) * ew.bulletSpeed;
                    if (Math.abs(dFromShooter - waveR) > 7.0 * ew.bulletSpeed) continue;
                    double exactErr = Math.abs(rawDrop - ew.bulletDamage);
                    double simFireRem = energyDrop - ew.bulletDamage;
                    double sc = (exactErr <= 0.16)
                            ? exactErr
                            : ((gunCouldFire && simFireRem > 0.09 && simFireRem <= 3.01) ? (0.25 + (time - ew.fireTime) * 0.005) : Double.POSITIVE_INFINITY);
                    if (sc < bestOvErr) {
                        bestOvErr = sc;
                        bestOverlap = ew;
                    }
                }
                if (bestOverlap != null) {
                    double exactErr = Math.abs(rawDrop - bestOverlap.bulletDamage);
                    double simFireRem = energyDrop - bestOverlap.bulletDamage;
                    if (exactErr <= 0.16) {
                        // Cross-Bot Hit ONLY: train shooter's gun profile 9x faster & credit shooter's +3p energy!
                        recordCrossBotMeleeHit(bestOverlap, st, ex, ey);
                        energyDrop = 0.0;
                    } else if (gunCouldFire && simFireRem > 0.09 && simFireRem <= 3.01) {
                        // Simultaneous Hit + Fire: BOTH learn from the hit AND detect st's fired bullet!
                        recordCrossBotMeleeHit(bestOverlap, st, ex, ey);
                        energyDrop = simFireRem;
                    }
                }
            }
            if (energyDrop > 0.09 && energyDrop <= 3.01 && gunCouldFire) {
                enemyFiredThisTick = true;
                double bulletPower = clamp(energyDrop, 0.1, 3.0);
                long estFireTime;
                double fireX, fireY;
                int ticksBack;
                if (dtScan == 1) {
                    estFireTime = time - 1;
                    fireX = st.x;
                    fireY = st.y;
                    // Exact Robocode T-2 wave surfing alignment: enemy fired at T-1 using our state scanned at T-2!
                    ticksBack = Math.min(1, Math.max(0, myHistory.size() - 1));
                } else {
                    // Interpolate true fire time & origin across multi-tick Melee radar sweeps!
                    long earliestCool = st.lastScanTime + (long) Math.ceil(Math.max(0.0, prevGunHeat) / 0.1 - 1e-6);
                    long loFire = Math.min(time - 1, Math.max(st.lastScanTime, earliestCool));
                    estFireTime = (loFire + (time - 1)) / 2;
                    double alpha = clamp((double) (estFireTime - st.lastScanTime) / dtScan, 0.0, 1.0);
                    fireX = st.x + (ex - st.x) * alpha;
                    fireY = st.y + (ey - st.y) * alpha;
                    int maxBack = Math.max(0, myHistory.size() - 1);
                    ticksBack = (int) clamp((time - 1) - estFireTime + 1, 0, Math.min(14, maxBack));
                }
                st.estGunHeat = Math.max(0.0, (1.0 + bulletPower / 5.0) - 0.1 * Math.max(1, time - estFireTime));
                spawnEnemyWave(st, model, bulletPower, fireX, fireY, estFireTime, ticksBack, isMeleeNow, dtScan);
            }
        }
        // Spawn lightweight Virtual Surf Wave every 4 ticks in 1v1 to rapidly train our Flattener!
        if (!isMeleeNow && !enemyFiredThisTick && st.lastScanTime >= 0 && dtScan == 1 && (time % 4 == 0)) {
            spawnVirtualSurfWave(st, model, model.enemyBulletPower, st.x, st.y, time - 1);
        }
        st.pendingEnergyGain = 0.0;
        st.pendingEnergyLoss = 0.0;

        // Compute kinematic derivatives
        long prevScanTime = st.lastScanTime;
        double dH = (prevScanTime >= 0) ? Utils.normalRelativeAngle(eHeading - st.heading) : 0.0;
        double accel = (prevScanTime >= 0) ? (eVel - st.velocity) : 0.0;
        double latVel = eVel * Math.sin(eHeading - absBearing);
        double advVel = -eVel * Math.cos(eHeading - absBearing);
        if (Math.abs(latVel) > 0.25) {
            st.lastOrbitDir = (latVel >= 0) ? 1 : -1;
        }

        st.prevX = (prevScanTime >= 0) ? st.x : ex;
        st.prevY = (prevScanTime >= 0) ? st.y : ey;
        st.x = ex;
        st.y = ey;
        st.heading = eHeading;
        st.velocity = eVel;
        double dtScanD = (prevScanTime >= 0) ? Math.max(1.0, time - prevScanTime) : 1.0;
        st.dHeading = (prevScanTime >= 0 && dtScanD <= 10.0) ? clamp(dH / dtScanD, -0.175, 0.175) : 0.0;
        st.energy = eEnergy;
        st.distance = dist;
        st.absBearing = absBearing;
        st.alive = true;
        st.lastScanTime = time;

        st.history.push(time, ex, ey, eHeading, eVel, accel, st.dHeading, latVel, advVel, st.lastOrbitDir);

        // Feed Play-It-Forward (PIF) cross-round pattern tape (1v1) AND Melee 2D DC-PIF Engine (Melee!)
        double minW = Math.min(Math.min(ex - WALL_MARGIN, bfWidth - WALL_MARGIN - ex),
                Math.min(ey - WALL_MARGIN, bfHeight - WALL_MARGIN - ey));
        boolean continuous = (prevScanTime >= 0 && (time - prevScanTime) == 1);
        model.pifMatcher.record(eVel, st.dHeading, clamp(minW / 200.0, 0.0, 1.0), continuous);
        if (getOthers() <= 1) {
            double moveDir1v1 = (Math.abs(eVel) > 0.2) ? (eVel >= 0.0 ? 1.0 : -1.0) : (st.lastMoveDir != 0 ? st.lastMoveDir : 1.0);
            st.lastMoveDir = (moveDir1v1 >= 0.0) ? 1 : -1;
            double[] f1v1 = extractFeatures(st.history, myX, myY, eEnergy, getEnergy(), 1.9, 1, 0);
            model.dcPif1v1.record(getRoundNum(), time, eVel, st.dHeading, st.lastMoveDir, st.lastOrbitDir, f1v1);
        }

        if (getOthers() > 1) {
            // Compute Melee-Invariant 12-dim feature vector (forward/reverse & left/right reflection invariant + alive-opponent context):
            double moveDirVal = (Math.abs(eVel) > 0.2) ? (eVel >= 0.0 ? 1.0 : -1.0) : (st.lastMoveDir != 0 ? st.lastMoveDir : 1.0);
            st.lastMoveDir = (moveDirVal >= 0.0) ? 1 : -1;
            // Forward motion heading (always points along actual travel direction, whether driving forward or reversing!)
            double moveH = (st.lastMoveDir >= 0) ? eHeading : Utils.normalAbsoluteAngle(eHeading + Math.PI);

            // Find enemy's OWN closest living neighbor (including us!)
            double nearestD = Point2D.distance(ex, ey, myX, myY);
            double nearestX = myX, nearestY = myY;
            for (EnemyState other : enemies.values()) {
                if (!other.alive || other == st) continue;
                double dO = Point2D.distance(ex, ey, other.x, other.y);
                if (dO < nearestD) {
                    nearestD = dO;
                    nearestX = other.x;
                    nearestY = other.y;
                }
            }
            double angToNearest = absoluteBearing(ex, ey, nearestX, nearestY);
            // Measure neighbor side RELATIVE TO moveH (NOT raw body heading!), so wall & lateral reflection stay 100% aligned!
            double relNearest = Utils.normalRelativeAngle(angToNearest - moveH);
            int neighborSide = (relNearest >= 0.0) ? 1 : -1;

            // Forward & lateral wall distances relative to travel heading moveH
            double fwdWallD = rayDistToWall(ex, ey, moveH);
            double leftWallD = rayDistToWall(ex, ey, Utils.normalAbsoluteAngle(moveH - Math.PI * 0.5));
            double rightWallD = rayDistToWall(ex, ey, Utils.normalAbsoluteAngle(moveH + Math.PI * 0.5));
            double nearSideWall = (neighborSide > 0) ? rightWallD : leftWallD;
            double farSideWall = (neighborSide > 0) ? leftWallD : rightWallD;

            int tVelChg = st.history.ticksSinceVelocityChange(0);
            int tDirChg = st.history.ticksSinceDirectionChange(0);
            double d10 = st.history.distanceTraveled(0, 10);
            double d20 = st.history.distanceTraveled(0, 20);
            double dtGap = (prevScanTime >= 0) ? Math.max(1.0, time - prevScanTime) : 1.0;
            double rateDH = (prevScanTime >= 0 && dtGap <= 10) ? clamp(dH / dtGap, -0.175, 0.175) : 0.0;
            double rateAccel = (prevScanTime >= 0 && dtGap <= 10) ? clamp(accel / dtGap, -2.0, 2.0) : 0.0;

            double[] meleeFeats = new double[]{
                    (8.0 + eVel * st.lastMoveDir) * 0.377,
                    (2.0 + rateAccel * st.lastMoveDir) * 1.126,
                    (rateDH * neighborSide + 0.1745) * 13.815,
                    (1.0 / (1.0 + tVelChg / 14.0)) * 4.50,
                    (1.0 / (1.0 + fwdWallD / 200.0)) * 6.10,
                    (1.0 / (1.0 + tDirChg / 10.0)) * 2.57,
                    (1.0 / (1.0 + nearestD / 200.0)) * 7.23,
                    (d10 / 80.0) * 3.0,
                    (d20 / 160.0) * 2.5,
                    (1.0 / (1.0 + nearSideWall / 200.0)) * 4.8,
                    (1.0 / (1.0 + farSideWall / 200.0)) * 4.8,
                    clamp(getOthers() / 10.0, 0.0, 1.0) * 3.0
            };
            double[] meleeCoreFeats = new double[]{
                    (8.0 + eVel * st.lastMoveDir) * 0.377,
                    (2.0 + rateAccel * st.lastMoveDir) * 1.126,
                    (rateDH * neighborSide + 0.1745) * 13.815,
                    (1.0 / (1.0 + fwdWallD / 200.0)) * 6.10,
                    (1.0 / (1.0 + nearestD / 200.0)) * 7.23,
                    (1.0 / (1.0 + nearSideWall / 200.0)) * 4.8
            };
            model.meleePif.record(getRoundNum(), time, ex, ey, moveH, eVel, rateDH, st.lastMoveDir, neighborSide, meleeFeats, meleeCoreFeats);

            // Bot-Body Human-Shield Shadows: paint shadow bins wherever this robot crossed any active wave!
            if (prevScanTime >= 0 && (time - prevScanTime) <= 14) {
                int steps = (int) Math.max(1, time - prevScanTime);
                double sdx = (ex - st.prevX) / steps;
                double sdy = (ey - st.prevY) / steps;
                for (EnemyWave ew : enemyWaves) {
                    if (!ew.isMeleeWave || ew.ownerName.equals(name)) continue;
                    for (int s = 0; s <= steps; s++) {
                        long tTest = prevScanTime + s;
                        double wR = (tTest - ew.fireTime) * ew.bulletSpeed;
                        if (wR <= 0.0) continue;
                        double px = st.prevX + sdx * s;
                        double py = st.prevY + sdy * s;
                        double dP = Point2D.distance(ew.fireX, ew.fireY, px, py);
                        if (wR > dP + 20.0) break;
                        if (wR >= dP - 20.0 && dP > 25.0) {
                            ew.markShadow(absoluteBearing(ew.fireX, ew.fireY, px, py), 36.0 / dP);
                        }
                    }
                }
            }
        }

        // Tight 1v1 radar lock immediately inside onScannedRobot for zero-slip tracking
        if (getOthers() == 1) {
            double radarTurn = Utils.normalRelativeAngle(absBearing - getRadarHeadingRadians());
            double extra = Math.min(Math.atan(36.0 / Math.max(1.0, dist)), Rules.RADAR_TURN_RATE_RADIANS * 0.5);
            radarTurn += (radarTurn < 0 ? -extra : extra);
            setTurnRadarRightRadians(radarTurn);
        }
    }

    @Override
    public void onHitByBullet(HitByBulletEvent e) {
        if (useDuelMode && activeDuel != null) {
            activeDuel.onHitByBullet(e, this);
            return;
        }
        String name = e.getName();
        EnemyState st = enemies.get(name);
        double power = e.getPower();
        if (st != null) {
            st.pendingEnergyGain += 3.0 * power;
            if (getOthers() > 1) {
                st.aggroBoost = Math.min(3.0, st.aggroBoost + 0.85);
            }
        }
        roundEnemyDmg += 4.0 * power + (power > 1.0 ? 2.0 * (power - 1.0) : 0.0);

        Bullet b = e.getBullet();
        EnemyWave hitWave = findMatchingEnemyWave(b.getX(), b.getY(), b.getVelocity(), name);
        if (hitWave != null) {
            double hitGF = offsetToGF(Utils.normalRelativeAngle(e.getHeadingRadians() - hitWave.directAngle),
                    hitWave.orbitDir, hitWave.meaFwd, hitWave.meaRev);
            EnemyModel model = enemyModels.computeIfAbsent(name, EnemyModel::new);
            if (hitWave.isMeleeWave) {
                // Keep Melee surfing hits isolated from 1v1 surfing & flattener hit-rate!
                model.recordMeleeSurfHit(hitWave, hitGF, e.getHeadingRadians(), 1.0, true);
            } else {
                model.recordSurfHit(hitWave, hitGF, 1.0, true);
            }
            enemyWaves.remove(hitWave);
            refreshEnemyWaveDangers(name, model);
        }
    }

    @Override
    public void onBulletHitBullet(BulletHitBulletEvent e) {
        if (useDuelMode && activeDuel != null) {
            activeDuel.onBulletHitBullet(e, this);
            return;
        }
        Bullet enemyBullet = e.getHitBullet();
        if (enemyBullet == null) return;
        String name = enemyBullet.getName();
        EnemyWave hitWave = findMatchingEnemyWave(
                enemyBullet.getX(), enemyBullet.getY(), enemyBullet.getVelocity(), name
        );
        if (hitWave != null) {
            double hitGF = offsetToGF(Utils.normalRelativeAngle(enemyBullet.getHeadingRadians() - hitWave.directAngle),
                    hitWave.orbitDir, hitWave.meaFwd, hitWave.meaRev);
            EnemyModel model = enemyModels.computeIfAbsent(name, EnemyModel::new);
            if (hitWave.isMeleeWave) {
                model.recordMeleeSurfHit(hitWave, hitGF, enemyBullet.getHeadingRadians(), 0.75, false);
            } else {
                model.recordSurfHit(hitWave, hitGF, 0.75, false);
            }
            // Mark bullet shadow so we know that angle was blocked
            hitWave.shadows.add(new double[]{hitGF - 0.08, hitGF + 0.08});
            enemyWaves.remove(hitWave);
            refreshEnemyWaveDangers(name, model);
        }
    }

    private void refreshEnemyWaveDangers(String ownerName, EnemyModel model) {
        for (EnemyWave w : enemyWaves) {
            if (w.ownerName.equals(ownerName)) {
                if (w.isMeleeWave) {
                    w.dangerBins = model.predictMeleeSurfDanger(w.features, w.meleeLinGF);
                } else {
                    w.dangerBins = model.predictSurfDanger(w.features, w.halfBotGF, w.linGF, w.circGF, w.apmProbs);
                }
                rebuildWaveDangerPrefix(w);
            }
        }
    }

    @Override
    public void onBulletHit(BulletHitEvent e) {
        if (useDuelMode && activeDuel != null) {
            activeDuel.onBulletHit(e, this);
            return;
        }
        String name = e.getName();
        EnemyState st = enemies.get(name);
        if (st != null) {
            double p = e.getBullet().getPower();
            double dmg = 4.0 * p + (p > 1.0 ? 2.0 * (p - 1.0) : 0.0);
            st.pendingEnergyLoss += dmg;
            st.myDamageDealt += dmg;
            roundMyDmg += dmg;
        }
        EnemyModel model = enemyModels.get(name);
        if (model != null && getOthers() > 1) {
            model.meleeHits++;
            model.meleeRecentHits += 1.0;
        }
        if (model != null && getOthers() <= 1) {
            model.realHits++;
            model.recentHitSum += 1.0;
            // Mark nearby airborne GunWaves as didHit=true (Wave Surfers shift immediately on hit!)
            Bullet b = e.getBullet();
            long hitFireTime = -1000;
            for (GunWave gw : gunWaves) {
                if (gw.isReal && gw.bullet == b) {
                    gw.didHit = true;
                    hitFireTime = gw.fireTime;
                    break;
                }
            }
            if (hitFireTime >= 0) {
                for (GunWave gw : gunWaves) {
                    if (Math.abs(gw.fireTime - hitFireTime) <= 3) {
                        gw.didHit = true;
                    }
                }
            }
        }
    }

    @Override
    public void onRobotDeath(RobotDeathEvent e) {
        EnemyState st = enemies.get(e.getName());
        if (st != null) {
            st.alive = false;
        }
        enemyWaves.removeIf(w -> w.ownerName.equals(e.getName()));
    }

    @Override
    public void onHitRobot(HitRobotEvent e) {
        if (useDuelMode && activeDuel != null) {
            activeDuel.onHitRobot(e, this);
            return;
        }
        EnemyState st = enemies.get(e.getName());
        if (st != null) {
            st.pendingEnergyLoss += 0.6;
        }
    }

    @Override
    public void onSkippedTurn(SkippedTurnEvent e) {
        if (useDuelMode && activeDuel != null) {
            activeDuel.onSkippedTurn(this);
        }
    }

    @Override
    public void onDeath(DeathEvent e) {
        if (useDuelMode && activeDuel != null) {
            activeDuel.onDeath();
        }
    }

    // =========================================================================
    // 23-DIMENSIONAL FEATURE EXTRACTOR (TEMPORAL, SPATIAL & SEQUENTIAL CONTEXT)
    // =========================================================================
    private double[] extractFeatures(
            StateRingBuffer targetHist,
            double originX, double originY,
            double targetEnergy, double shooterEnergy,
            double bulletPower, int othersCount,
            int ticksBack
    ) {
        return extractFeatures(targetHist, originX, originY, targetEnergy, shooterEnergy, bulletPower, othersCount, ticksBack, 0.0, 0.0);
    }

    private double[] extractFeatures(
            StateRingBuffer targetHist,
            double originX, double originY,
            double targetEnergy, double shooterEnergy,
            double bulletPower, int othersCount,
            int ticksBack,
            double seqPrevGf, double seqFireGap
    ) {
        double[] f = new double[NUM_FEATURES];
        StateSnapshot s = targetHist.getBack(ticksBack);
        if (s == null) {
            return f;
        }
        StateSnapshot prev = targetHist.getBack(ticksBack + 1);

        double dist = Point2D.distance(originX, originY, s.x, s.y);
        double bulletSpeed = 20.0 - 3.0 * clamp(bulletPower, 0.1, 3.0);
        double flightTime = dist / Math.max(1.0, bulletSpeed);
        double absBearing = absoluteBearing(originX, originY, s.x, s.y);

        double latVel = s.v * Math.sin(s.h - absBearing);
        double advVel = -s.v * Math.cos(s.h - absBearing);
        int orbitDir = (Math.abs(latVel) > 0.25) ? (latVel >= 0 ? 1 : -1) : s.orbitDir;
        if (orbitDir == 0) orbitDir = 1;

        double prevVel = (prev != null) ? prev.v : s.v;
        // Sign-invariant speed acceleration: always -2 when braking, 0 when coasting, +1 when accelerating regardless of reverse drive!
        double accel = Math.abs(s.v) - Math.abs(prevVel);
        double maxTurn = Math.toRadians(10.0 - 0.75 * Math.abs(s.v));
        double turnRateNorm = (maxTurn > 1e-5) ? clamp((s.dH * orbitDir) / maxTurn, -1.0, 1.0) : 0.0;

        // Exact orbital wall distances (forward in current orbit direction & reverse)
        double maxEscape = Math.asin(Math.min(1.0, 8.0 / bulletSpeed));
        double wallFwd = computeOrbitalWallDistance(originX, originY, dist, absBearing, orbitDir, maxEscape);
        double wallRev = computeOrbitalWallDistance(originX, originY, dist, absBearing, -orbitDir, maxEscape);

        // Direct minimum distance to any battlefield wall
        double minWallDist = Math.min(
                Math.min(s.x - WALL_MARGIN, bfWidth - WALL_MARGIN - s.x),
                Math.min(s.y - WALL_MARGIN, bfHeight - WALL_MARGIN - s.y)
        );

        // Temporal memory: time since velocity change, direction change, and deceleration (key Wave Surfer reaction timer!)
        int timeSinceVelChange = targetHist.ticksSinceVelocityChange(ticksBack);
        int timeSinceDirChange = targetHist.ticksSinceDirectionChange(ticksBack);
        int timeSinceDecel = targetHist.ticksSinceDecel(ticksBack);

        // Multi-horizon displacement: distance traveled during 5, 10, 20, and 40 ticks
        double dist5 = targetHist.distanceTraveled(ticksBack, 5);
        double dist10 = targetHist.distanceTraveled(ticksBack, 10);
        double dist20 = targetHist.distanceTraveled(ticksBack, 20);
        double dist40 = targetHist.distanceTraveled(ticksBack, 40);

        // Velocity heading (100% forward/reverse invariant!)
        double velH = (s.v >= 0.0) ? s.h : Utils.normalAbsoluteAngle(s.h + Math.PI);

        // Normalize all 23 features cleanly to ~[0, 1] or [-1, 1]
        f[0] = clamp(dist / 1000.0, 0.0, 1.5);
        f[1] = clamp(flightTime / 75.0, 0.0, 1.5);
        f[2] = clamp(Math.abs(latVel) / 8.0, 0.0, 1.0);
        f[3] = clamp(advVel / 8.0, -1.0, 1.0);
        f[4] = clamp(accel / 2.0, -1.0, 1.0);
        f[5] = clamp(Math.abs(prevVel) / 8.0, 0.0, 1.0);
        f[6] = turnRateNorm;
        f[7] = clamp(wallFwd, 0.0, 1.5);
        f[8] = clamp(wallRev, 0.0, 1.5);
        f[9] = clamp(minWallDist / 400.0, 0.0, 1.0);
        f[10] = clamp(timeSinceVelChange / Math.max(8.0, flightTime), 0.0, 1.5);
        f[11] = clamp(timeSinceDirChange / Math.max(8.0, flightTime), 0.0, 1.5);
        f[12] = clamp(dist5 / 40.0, 0.0, 1.0);
        f[13] = clamp(dist10 / 80.0, 0.0, 1.0);
        f[14] = clamp(dist20 / 160.0, 0.0, 1.0);
        f[15] = clamp(dist40 / 320.0, 0.0, 1.0);
        f[16] = clamp((shooterEnergy - targetEnergy) / 100.0, -1.0, 1.0);
        f[17] = (othersCount > 1) ? clamp(othersCount / 10.0, 0.0, 1.5) : clamp(bulletPower / 3.0, 0.0, 1.0);
        f[18] = clamp(timeSinceDecel / Math.max(8.0, flightTime), 0.0, 1.5);
        f[19] = Math.sin(velH - absBearing) * orbitDir;
        f[20] = Math.cos(velH - absBearing);
        f[21] = clamp((seqPrevGf + 1.0) * 0.5, 0.0, 1.0);
        f[22] = clamp(seqFireGap, 0.0, 1.0);

        return f;
    }

    /**
     * Computes how many Max Escape Angles the target can orbit before hitting a wall
     * (normalized to [0, 1.5], where 1.0 means full escape angle available without wall contact).
     */
    private double computeOrbitalWallDistance(
            double originX, double originY, double dist,
            double absBearing, int dir, double maxEscapeAngle
    ) {
        double step = 0.05;
        double limit = 1.5;
        for (double ratio = step; ratio <= limit; ratio += step) {
            double ang = absBearing + dir * ratio * maxEscapeAngle;
            double px = originX + Math.sin(ang) * dist;
            double py = originY + Math.cos(ang) * dist;
            if (!fieldRect.contains(px, py)) {
                return ratio - step;
            }
        }
        return limit;
    }

    // =========================================================================
    // RADAR SYSTEM (1v1 INFINITY LOCK & MELEE OPTIMAL OLDEST-SCANNED SWEEP)
    // =========================================================================
    private void updateRadar(long time, EnemyState target) {
        int others = getOthers();
        if (others == 0) return;

        if (others == 1) {
            if (target == null || (time - target.lastScanTime) > 2) {
                setTurnRadarRightRadians(Double.POSITIVE_INFINITY * radarDir);
            } else {
                double turn = Utils.normalRelativeAngle(target.absBearing - getRadarHeadingRadians());
                double extra = Math.min(Math.atan(36.0 / Math.max(1.0, target.distance)), Rules.RADAR_TURN_RATE_RADIANS * 0.5);
                turn += (turn < 0 ? -extra : extra);
                setTurnRadarRightRadians(turn);
            }
            return;
        }

        // Melee optimal radar:
        // 1) If we haven't seen all living robots yet, keep sweeping continuously.
        int seenAlive = 0;
        EnemyState oldest = null;
        for (EnemyState st : enemies.values()) {
            if (st.alive) {
                seenAlive++;
                if (oldest == null || st.lastScanTime < oldest.lastScanTime) {
                    oldest = st;
                }
            }
        }

        if (seenAlive < others || oldest == null) {
            setTurnRadarRightRadians(Double.POSITIVE_INFINITY * radarDir);
            return;
        }

        // 2) In crowd Melee (4+ opponents), NEVER pause the sweep for target lock (keeps dtScan at 6-7 ticks!).
        //    Only snap-lock for 1 tick in late melee (2-3 opponents) when gun is about to fire!
        long oldestAge = time - oldest.lastScanTime;
        if (others <= 3 && target != null && getGunHeat() <= 0.11 && (time - target.lastScanTime) >= 2 && oldestAge < 8) {
            double liveBear = absoluteBearing(getX(), getY(), target.x, target.y);
            double turn = Utils.normalRelativeAngle(liveBear - getRadarHeadingRadians());
            radarDir = (turn >= 0.0) ? 1.0 : -1.0;
            turn += (turn < 0.0 ? -0.32 : 0.32);
            setTurnRadarRightRadians(turn);
            return;
        }

        // 3) In late Melee (2-3 opponents left), use minimal-arc sweep if all opponents lie inside a <185 deg sector!
        if (others <= 3 && oldestAge < 12) {
            double myX = getX();
            double myY = getY();
            double rHead = getRadarHeadingRadians();
            double[] bears = new double[seenAlive];
            int bi = 0;
            for (EnemyState st : enemies.values()) {
                if (st.alive) {
                    bears[bi++] = Utils.normalAbsoluteAngle(absoluteBearing(myX, myY, st.x, st.y));
                }
            }
            Arrays.sort(bears);
            double maxGap = 0.0;
            int gapIdx = 0;
            for (int i = 0; i < bears.length; i++) {
                double next = (i + 1 < bears.length) ? bears[i + 1] : (bears[0] + 2.0 * Math.PI);
                double gap = next - bears[i];
                if (gap > maxGap) {
                    maxGap = gap;
                    gapIdx = i;
                }
            }
            double arcSpan = 2.0 * Math.PI - maxGap;
            if (arcSpan < Math.toRadians(185.0)) {
                double arcStart = bears[(gapIdx + 1) % bears.length];
                double arcEnd = bears[gapIdx];
                double dStart = Utils.normalRelativeAngle(arcStart - rHead);
                double dEnd = Utils.normalRelativeAngle(arcEnd - rHead);
                double targetAng = (Math.abs(dStart) > Math.abs(dEnd)) ? arcStart : arcEnd;
                double turn = Utils.normalRelativeAngle(targetAng - rHead);
                radarDir = (turn >= 0.0) ? 1.0 : -1.0;
                setTurnRadarRightRadians(Double.POSITIVE_INFINITY * radarDir);
                return;
            }
        }

        // 4) Sweep toward the oldest-scanned living enemy (keeps ALL 9 bots fresh for Multi-Wave Surfing & PIF!)
        double bearingToOldest = absoluteBearing(getX(), getY(), oldest.x, oldest.y);
        double turn = Utils.normalRelativeAngle(bearingToOldest - getRadarHeadingRadians());
        radarDir = (turn >= 0.0) ? 1.0 : -1.0;
        setTurnRadarRightRadians(Double.POSITIVE_INFINITY * radarDir);
    }

    // =========================================================================
    // TARGET SELECTION (1v1 & MELEE)
    // =========================================================================
    private EnemyState selectTarget(long time) {
        EnemyState best = null;
        double bestScore = Double.POSITIVE_INFINITY;
        double myX = getX();
        double myY = getY();
        boolean isMelee = getOthers() > 1;
        double gunH = getGunHeadingRadians();
        boolean gunNearlyCool = getGunHeat() <= 0.45;

        for (EnemyState st : enemies.values()) {
            if (!st.alive) continue;
            long age = time - st.lastScanTime;
            if (age > 45) continue;

            double dist = Point2D.distance(myX, myY, st.x, st.y);
            // Favor close enemies, low-energy kill targets, fresh scans, and aligned gun in Melee!
            double closeBonus = (dist < 230.0) ? 0.78 : 1.0;
            double energyFactor = 0.62 + 0.38 * clamp(st.energy / 100.0, 0.0, 1.0);
            double agePenalty = 1.0 + age * 0.05;
            double hysteresis = (st.name.equals(primaryTargetName)) ? (isMelee && gunNearlyCool ? 0.80 : 0.88) : 1.0;
            double turnCost = 1.0;
            if (isMelee && gunNearlyCool) {
                double bearing = absoluteBearing(myX, myY, st.x, st.y);
                double gunDiff = Math.abs(Utils.normalRelativeAngle(bearing - gunH));
                turnCost = 1.0 + 0.38 * (gunDiff / Math.PI);
            }
            double score = dist * closeBonus * energyFactor * agePenalty * hysteresis * turnCost;

            if (score < bestScore) {
                bestScore = score;
                best = st;
            }
        }
        return best;
    }

    private EnemyState getClosestEnemy(double x, double y) {
        EnemyState best = null;
        double bestDist = Double.POSITIVE_INFINITY;
        for (EnemyState st : enemies.values()) {
            if (!st.alive) continue;
            double d = Point2D.distance(x, y, st.x, st.y);
            if (d < bestDist) {
                bestDist = d;
                best = st;
            }
        }
        return best;
    }

    // =========================================================================
    // ENEMY WAVE SPAWNING & MANAGEMENT (1v1 TRUE SURFING + MELEE WAVE TRACKING)
    // =========================================================================
    private void spawnEnemyWave(
            EnemyState shooter, EnemyModel model, double bulletPower,
            double fireX, double fireY, long fireTime, int ticksBack, boolean isMeleeWave, long scanGap
    ) {
        double bulletSpeed = 20.0 - 3.0 * bulletPower;
        StateSnapshot mySnap = myHistory.getBack(ticksBack);
        if (mySnap == null) return;

        double directAngle = absoluteBearing(fireX, fireY, mySnap.x, mySnap.y);
        double latVel = mySnap.v * Math.sin(mySnap.h - directAngle);
        int orbitDir = (Math.abs(latVel) > 0.25) ? (latVel >= 0 ? 1 : -1) : mySnap.orbitDir;
        if (orbitDir == 0) orbitDir = 1;

        double[] features = extractFeatures(
                myHistory, fireX, fireY,
                getEnergy(), shooter.energy,
                bulletPower, getOthers(), ticksBack,
                model.prevSurfHitGf, 0.0
        );

        EnemyWave wave = new EnemyWave();
        wave.ownerName = shooter.name;
        wave.fireX = fireX;
        wave.fireY = fireY;
        wave.fireTime = fireTime;
        wave.bulletPower = bulletPower;
        wave.bulletSpeed = bulletSpeed;
        wave.bulletDamage = 4.0 * bulletPower + (bulletPower > 1.0 ? 2.0 * (bulletPower - 1.0) : 0.0);
        wave.scanGap = clamp(scanGap, 1.0, 14.0);
        wave.directAngle = directAngle;
        wave.orbitDir = orbitDir;
        double naiveMEA = Math.asin(Math.min(1.0, 8.0 / bulletSpeed));
        wave.maxEscapeAngle = naiveMEA;
        wave.isMeleeWave = isMeleeWave;
        wave.features = features;

        double snapDist = Point2D.distance(fireX, fireY, mySnap.x, mySnap.y);
        if (isMeleeWave) {
            wave.initShadows();
            // Snapshot all living targets at fire time for Cross-Bot Gun Learning (9x faster Melee surfing adaptation!)
            wave.snapCount = 0;
            for (EnemyState o : enemies.values()) {
                if (!o.alive || o.name.equals(shooter.name) || wave.snapCount >= 10) continue;
                int si = wave.snapCount++;
                wave.snapName[si] = o.name;
                wave.snapX[si] = o.x;
                wave.snapY[si] = o.y;
                wave.snapH[si] = o.heading;
                wave.snapV[si] = o.velocity;
            }
            wave.meaFwd = naiveMEA;
            wave.meaRev = naiveMEA;
            wave.halfBotGF = Math.atan(18.0 / Math.max(36.0, snapDist)) / Math.max(0.05, naiveMEA);

            // Compute exact 3 analytical aim lines: Head-On, Linear, Circular!
            wave.meleeAngHO = directAngle;
            double lx = mySnap.x, ly = mySnap.y;
            double cx = mySnap.x, cy = mySnap.y, ch = mySnap.h;
            double maxX = fieldRect.getMaxX(), maxY = fieldRect.getMaxY();
            boolean linDone = false, circDone = false;
            for (int t = 1; t <= 75; t++) {
                double br = t * bulletSpeed;
                if (!linDone) {
                    lx = clamp(lx + Math.sin(mySnap.h) * mySnap.v, WALL_MARGIN, maxX);
                    ly = clamp(ly + Math.cos(mySnap.h) * mySnap.v, WALL_MARGIN, maxY);
                    if (Point2D.distance(fireX, fireY, lx, ly) <= br) linDone = true;
                }
                if (!circDone) {
                    ch = Utils.normalAbsoluteAngle(ch + mySnap.dH);
                    cx = clamp(cx + Math.sin(ch) * mySnap.v, WALL_MARGIN, maxX);
                    cy = clamp(cy + Math.cos(ch) * mySnap.v, WALL_MARGIN, maxY);
                    if (Point2D.distance(fireX, fireY, cx, cy) <= br) circDone = true;
                }
                if (linDone && circDone) break;
            }
            wave.meleeAngLin = absoluteBearing(fireX, fireY, lx, ly);
            wave.meleeAngCirc = absoluteBearing(fireX, fireY, cx, cy);
            wave.meleeLinGF = computeGuessFactor(wave, cx, cy);
            wave.dangerBins = model.predictMeleeSurfDanger(features, wave.meleeLinGF);

            // True Melee Target Likelihood: strong floor (0.55 close / 0.38 far) so long-range multi-target snipers are ALWAYS surfed!
            double minOtherD = snapDist;
            for (EnemyState o : enemies.values()) {
                if (!o.alive || o.name.equals(shooter.name)) continue;
                double dO = Point2D.distance(fireX, fireY, o.x, o.y);
                if (dO < minOtherD) minOtherD = dO;
            }
            double ratioMe = minOtherD / Math.max(1.0, snapDist);
            double minFloor = (snapDist < 420.0) ? 0.55 : 0.38;
            wave.meleeTargetLikelihood = clamp(ratioMe * ratioMe * (1.0 + 0.25 * shooter.aggroBoost), minFloor, 1.0);

            // Live Anti-PIF Self-Prediction: predict exact 2D-PIF angle Top-10 Melee guns aim at us on this wave!
            if (selfMeleePif != null && selfMeleePif.tapeCount >= 30 && wave.meleeTargetLikelihood >= 0.30) {
                List<PifPoint> sCloud = selfMeleePif.predictCloud(
                        getRoundNum(), fireTime, fireX, fireY, bulletSpeed, fieldRect,
                        mySnap.x, mySnap.y, mySnap.h, mySnap.v, mySnap.dH
                );
                int kP = sCloud.size();
                if (kP >= 3) {
                    double[] pAngs = new double[kP];
                    double[] pWs = new double[kP];
                    for (int pi = 0; pi < kP; pi++) {
                        PifPoint pt = sCloud.get(pi);
                        pAngs[pi] = absoluteBearing(fireX, fireY, pt.x, pt.y);
                        pWs[pi] = pt.w;
                    }
                    double bw = Math.max(0.025, Math.atan(24.0 / Math.max(40.0, snapDist)));
                    double bestDens = -1.0;
                    double bestSelfAng = wave.meleeAngLin;
                    for (int pi = 0; pi < kP; pi++) {
                        double dens = 0.0;
                        double aI = pAngs[pi];
                        for (int pj = 0; pj < kP; pj++) {
                            double u = Utils.normalRelativeAngle(pAngs[pj] - aI) / bw;
                            dens += pWs[pj] / (1.0 + u * u);
                        }
                        if (dens > bestDens) {
                            bestDens = dens;
                            bestSelfAng = aI;
                        }
                    }
                    wave.meleeAngSelfPif = bestSelfAng;
                    wave.hasSelfPif = true;
                }
            }

            // Populate up to 5 likely stray-bullet target rays weighted by each other bot's closeness ratio!
            for (EnemyState o : enemies.values()) {
                if (!o.alive || o.name.equals(shooter.name)) continue;
                double doD = Math.max(40.0, Point2D.distance(fireX, fireY, o.x, o.y));
                double rO = minOtherD / doD;
                double wO = rO * rO;
                if (wO < 0.22) continue;
                double ox = o.x, oy = o.y, oh = o.heading;
                for (int t = 1; t <= 55; t++) {
                    oh = Utils.normalAbsoluteAngle(oh + o.dHeading);
                    ox = clamp(ox + Math.sin(oh) * o.velocity, WALL_MARGIN, maxX);
                    oy = clamp(oy + Math.cos(oh) * o.velocity, WALL_MARGIN, maxY);
                    if (Point2D.distance(fireX, fireY, ox, oy) <= t * bulletSpeed) break;
                }
                double rayAng = absoluteBearing(fireX, fireY, ox, oy);
                if (wave.otherTargetCount < 5) {
                    int idx = wave.otherTargetCount++;
                    wave.otherTargetAngles[idx] = rayAng;
                    wave.otherTargetWeights[idx] = clamp(wO, 0.0, 1.0);
                    wave.otherTargetDists[idx] = doD;
                } else {
                    int minIdx = 0;
                    for (int k = 1; k < 5; k++) {
                        if (wave.otherTargetWeights[k] < wave.otherTargetWeights[minIdx]) minIdx = k;
                    }
                    if (wO > wave.otherTargetWeights[minIdx]) {
                        wave.otherTargetAngles[minIdx] = rayAng;
                        wave.otherTargetWeights[minIdx] = clamp(wO, 0.0, 1.0);
                        wave.otherTargetDists[minIdx] = doD;
                    }
                }
            }
        } else {
            // Track enemy's responsive 1v1 bullet power for fast endgame Expected-Value adaptation!
            model.enemyBulletPower = 0.60 * model.enemyBulletPower + 0.40 * bulletPower;
            // Symmetric standard MEA (asin(8/v)) matches GuessFactor guns 1-to-1 with zero wall/velocity bin smearing!
            wave.meaFwd = naiveMEA;
            wave.meaRev = naiveMEA;
            wave.halfBotGF = clamp(Math.atan(18.0 / Math.max(36.0, snapDist)) / Math.max(0.06, naiveMEA), 0.025, 0.22);

            // Compute analytical Linear & Circular GFs + Symbolic APMFlattener prediction on OUR OWN movement!
            double lx = mySnap.x, ly = mySnap.y;
            double cx = mySnap.x, cy = mySnap.y, ch = mySnap.h;
            double maxX = fieldRect.getMaxX(), maxY = fieldRect.getMaxY();
            boolean linDone = false, circDone = false;
            for (int t = 1; t <= 80; t++) {
                double br = t * bulletSpeed;
                if (!linDone) {
                    lx = clamp(lx + Math.sin(mySnap.h) * mySnap.v, WALL_MARGIN, maxX);
                    ly = clamp(ly + Math.cos(mySnap.h) * mySnap.v, WALL_MARGIN, maxY);
                    if (Point2D.distance(fireX, fireY, lx, ly) <= br) linDone = true;
                }
                if (!circDone) {
                    ch = Utils.normalAbsoluteAngle(ch + mySnap.dH);
                    cx = clamp(cx + Math.sin(ch) * mySnap.v, WALL_MARGIN, maxX);
                    cy = clamp(cy + Math.cos(ch) * mySnap.v, WALL_MARGIN, maxY);
                    if (Point2D.distance(fireX, fireY, cx, cy) <= br) circDone = true;
                }
                if (linDone && circDone) break;
            }
            wave.linGF = computeGuessFactor(wave, lx, ly);
            wave.circGF = computeGuessFactor(wave, cx, cy);
            if (mySelfApmTape.count >= 45) {
                wave.apmProbs = mySelfApmTape.predict(
                        mySnap.x, mySnap.y, mySnap.h, mySnap.v,
                        fireX, fireY, bulletSpeed,
                        directAngle, orbitDir, wave.meaFwd, wave.meaRev, fieldRect
                );
            }
            wave.dangerBins = model.predictSurfDanger(features, wave.halfBotGF, wave.linGF, wave.circGF, wave.apmProbs);
        }
        rebuildWaveDangerPrefix(wave);

        // Cast shadows from any of our currently active outgoing bullets onto this new enemy wave!
        for (GunWave gw : gunWaves) {
            if (gw.isReal && gw.bullet != null && gw.bullet.isActive()) {
                castBulletShadowOntoWave(gw.bullet, wave, fireTime + 1);
            }
        }

        enemyWaves.add(wave);
    }

    /** Spawns a lightweight Virtual Surf Wave in 1v1 (T-2 aligned, symmetric MEA) to continuously feed our Dual-Window Flattener. */
    private void spawnVirtualSurfWave(
            EnemyState shooter, EnemyModel model, double bulletPower,
            double fireX, double fireY, long fireTime
    ) {
        int ticksBack = Math.min(1, Math.max(0, myHistory.size() - 1));
        StateSnapshot mySnap = myHistory.getBack(ticksBack);
        if (mySnap == null) return;
        double bp = clamp(bulletPower, 0.5, 3.0);
        double bulletSpeed = 20.0 - 3.0 * bp;
        double directAngle = absoluteBearing(fireX, fireY, mySnap.x, mySnap.y);
        double latVel = mySnap.v * Math.sin(mySnap.h - directAngle);
        int orbitDir = (Math.abs(latVel) > 0.25) ? (latVel >= 0 ? 1 : -1) : mySnap.orbitDir;
        if (orbitDir == 0) orbitDir = 1;

        double naiveMEA = Math.asin(Math.min(1.0, 8.0 / bulletSpeed));
        EnemyWave vw = new EnemyWave();
        vw.ownerName = shooter.name;
        vw.fireX = fireX;
        vw.fireY = fireY;
        vw.fireTime = fireTime;
        vw.bulletPower = bp;
        vw.bulletSpeed = bulletSpeed;
        vw.directAngle = directAngle;
        vw.orbitDir = orbitDir;
        vw.maxEscapeAngle = naiveMEA;
        vw.meaFwd = naiveMEA;
        vw.meaRev = naiveMEA;
        vw.features = extractFeatures(myHistory, fireX, fireY, getEnergy(), shooter.energy, bp, 1, ticksBack, model.prevSurfHitGf, 0.0);
        virtualSurfWaves.add(vw);
    }

    /** Computes exact angular shadow cast on an incoming EnemyWave by one of our active bullets. */
    private void castBulletShadowOntoWave(Bullet myBullet, EnemyWave w, long startTime) {
        if (myBullet == null || !myBullet.isActive()) return;
        double bh = myBullet.getHeadingRadians();
        double bSpeed = myBullet.getVelocity();
        double bx = myBullet.getX();
        double by = myBullet.getY();
        double vx = Math.sin(bh) * bSpeed;
        double vy = Math.cos(bh) * bSpeed;

        double prevDiff = Point2D.distance(w.fireX, w.fireY, bx, by) - (startTime - w.fireTime) * w.bulletSpeed;
        for (int t = 1; t <= 65; t++) {
            double nx = bx + vx * t;
            double ny = by + vy * t;
            if (!fieldRect.contains(nx, ny)) break;
            double waveR = (startTime + t - w.fireTime) * w.bulletSpeed;
            double d = Point2D.distance(w.fireX, w.fireY, nx, ny);
            double diff = d - waveR;
            if ((prevDiff >= 0.0 && diff <= 0.0) || (prevDiff <= 0.0 && diff >= 0.0)) {
                // Linear interpolation to exact crossing point
                double frac = Math.abs(prevDiff) / Math.max(1e-6, Math.abs(prevDiff) + Math.abs(diff));
                double ix = (bx + vx * (t - 1)) + vx * frac;
                double iy = (by + vy * (t - 1)) + vy * frac;
                double hitGF = computeGuessFactor(w, ix, iy);
                double halfShadow = Math.max(0.035, Math.atan(10.0 / Math.max(40.0, d)) / Math.max(0.05, w.maxEscapeAngle));
                w.shadows.add(new double[]{clamp(hitGF - halfShadow, -1.0, 1.0), clamp(hitGF + halfShadow, -1.0, 1.0)});
                if (w.isMeleeWave) {
                    w.markShadow(absoluteBearing(w.fireX, w.fireY, ix, iy), Math.max(0.05, 22.0 / Math.max(40.0, d)));
                }
                return;
            }
            prevDiff = diff;
        }
    }

    /** Cross-Bot Gun Learning: when enemy A hits enemy B in Melee, train A's surfing profile 9x faster! */
    private void recordCrossBotMeleeHit(EnemyWave w, EnemyState victim, double hitX, double hitY) {
        EnemyState shooter = enemies.get(w.ownerName);
        if (shooter != null) {
            shooter.pendingEnergyGain += 3.0 * w.bulletPower;
        }
        EnemyModel shooterModel = enemyModels.get(w.ownerName);
        if (shooterModel == null) return;
        double hitBearing = absoluteBearing(w.fireX, w.fireY, hitX, hitY);
        for (int i = 0; i < w.snapCount; i++) {
            if (!victim.name.equals(w.snapName[i])) continue;
            double fireBearing = absoluteBearing(w.fireX, w.fireY, w.snapX[i], w.snapY[i]);
            double latVel = w.snapV[i] * Math.sin(w.snapH[i] - fireBearing);
            int oDir = (latVel >= 0.0) ? 1 : -1;
            double off = Utils.normalRelativeAngle(hitBearing - fireBearing);
            double gf = (off * oDir) / Math.max(0.06, w.maxEscapeAngle);
            if (Math.abs(gf) <= 1.05) {
                shooterModel.recordCrossBotMeleeGf(clamp(gf, -1.0, 1.0), 0.65);
            }
            break;
        }
    }

    private void updateEnemyWaves(long time) {
        double myX = getX();
        double myY = getY();

        Iterator<EnemyWave> it = enemyWaves.iterator();
        while (it.hasNext()) {
            EnemyWave w = it.next();
            double prevTraveled = w.distanceTraveled;
            w.distanceTraveled = (time - w.fireTime) * w.bulletSpeed;
            double distToMe = Point2D.distance(w.fireX, w.fireY, myX, myY);

            // Track already-passed GF angles (if the wave swept past us without hitting, clear that air!)
            if (w.distanceTraveled >= distToMe - 25.5 && prevTraveled <= distToMe + 25.5) {
                double ang = absoluteBearing(w.fireX, w.fireY, myX, myY);
                double halfW = Math.atan(16.0 / Math.max(24.0, distToMe));
                double gf1 = offsetToGF(Utils.normalRelativeAngle(ang - halfW - w.directAngle), w.orbitDir, w.meaFwd, w.meaRev);
                double gf2 = offsetToGF(Utils.normalRelativeAngle(ang + halfW - w.directAngle), w.orbitDir, w.meaFwd, w.meaRev);
                w.passedMinGF = Math.min(w.passedMinGF, Math.min(gf1, gf2));
                w.passedMaxGF = Math.max(w.passedMaxGF, Math.max(gf1, gf2));
                w.hasPassed = true;
            }

            // Log Flattener visit at the EXACT tick the wave crosses our position & refresh Wave 2/3 dangers immediately!
            if (!w.flattenerLogged && w.distanceTraveled >= distToMe) {
                w.flattenerLogged = true;
                EnemyModel model = enemyModels.get(w.ownerName);
                if (model != null) {
                    double visitGF = computeGuessFactor(w, myX, myY);
                    if (getOthers() == 1) {
                        model.recordFlattenerVisit(w, visitGF);
                        refreshEnemyWaveDangers(w.ownerName, model);
                    } else if (w.isMeleeWave && w.meleeTargetLikelihood >= 0.45) {
                        model.recordMeleeFlatVisit(visitGF);
                    }
                }
            }

            // Remove wave once it has fully cleared our bounding box
            if (w.distanceTraveled > distToMe + 42.0) {
                it.remove();
            }
        }

        // Advance Virtual Surf Waves to continuously train our 1v1 Flattener!
        Iterator<EnemyWave> vit = virtualSurfWaves.iterator();
        while (vit.hasNext()) {
            EnemyWave vw = vit.next();
            double traveled = (time - vw.fireTime) * vw.bulletSpeed;
            double distToMe = Point2D.distance(vw.fireX, vw.fireY, myX, myY);
            if (traveled >= distToMe) {
                if (getOthers() == 1) {
                    EnemyModel model = enemyModels.get(vw.ownerName);
                    if (model != null) {
                        double visitGF = computeGuessFactor(vw, myX, myY);
                        model.recordVirtualFlattenerVisit(vw, visitGF);
                    }
                }
                vit.remove();
            }
        }
    }

    private EnemyWave findMatchingEnemyWave(double bx, double by, double bVel, String ownerName) {
        EnemyWave best = null;
        double bestErr = (getOthers() > 1) ? 95.0 : 55.0;
        long time = getTime();

        for (EnemyWave w : enemyWaves) {
            if (ownerName != null && !w.ownerName.equals(ownerName)) continue;
            if (Math.abs(w.bulletSpeed - bVel) > 0.6) continue;
            double dist = Point2D.distance(w.fireX, w.fireY, bx, by);
            double expected = (time - w.fireTime) * w.bulletSpeed;
            double err = Math.abs(dist - expected);
            if (err < bestErr) {
                bestErr = err;
                best = w;
            }
        }
        return best;
    }

    private double computeGuessFactor(EnemyWave w, double targetX, double targetY) {
        double angle = absoluteBearing(w.fireX, w.fireY, targetX, targetY);
        double offset = Utils.normalRelativeAngle(angle - w.directAngle);
        return offsetToGF(offset, w.orbitDir, w.meaFwd, w.meaRev);
    }

    // =========================================================================
    // MOVEMENT CONTROLLER (AUTOMATIC 1v1 TRUE SURFING / MELEE MRM SWITCH)
    // =========================================================================
    private void updateMovement(long time, EnemyState target) {
        if (getOthers() > 1) {
            doMeleeMovement(time);
        } else {
            do1v1WaveSurfing(time, target);
        }
    }

    // -------------------------------------------------------------------------
    // 1v1 MOVEMENT: 9-MANEUVER ORBITAL + DIVE + DELAYED-STOP 2/3-WAVE SURFING
    // -------------------------------------------------------------------------
    private double compute1v1IdealDist(EnemyModel ownerModel) {
        if (ownerModel == null || ownerModel.surfWavesSeen < 8) return 495.0;
        double eHr = ownerModel.getEffectiveEnemyHitRate();
        double myHr = ownerModel.getRollingHitRate();
        if (eHr > myHr + 0.03) {
            return clamp(530.0 + (eHr - myHr) * 600.0, 535.0, 585.0);
        }
        if (myHr > eHr + 0.10 && ownerModel.realShots > 12) {
            return 395.0;
        }
        return 495.0;
    }

    private void do1v1WaveSurfing(long time, EnemyState enemy) {
        List<EnemyWave> surfable = getSurfableWaves(time);

        if (surfable.isEmpty()) {
            debugPathCW.clear();
            debugPathCCW.clear();
            debugPathStop.clear();
            debugPathBest.clear();
            if (enemy != null) {
                if (enemy.energy <= 0.0) {
                    double ramAng = absoluteBearing(getX(), getY(), enemy.x, enemy.y);
                    setBackAsFront(ramAng, 8.0);
                    return;
                }
                EnemyModel m = enemyModels.get(enemy.name);
                double desiredDist = compute1v1IdealDist(m);
                double dist = enemy.distance;
                double attackAngle = clamp((desiredDist - dist) / 420.0, -0.20, 0.58);
                // If heading straight toward a corner when enemy is about to fire, pick the cleaner orbit direction
                double angCW = wallSmoothing(getX(), getY(), absoluteBearing(enemy.x, enemy.y, getX(), getY()) + (Math.PI / 2.0 - attackAngle), 1, dist);
                double angCCW = wallSmoothing(getX(), getY(), absoluteBearing(enemy.x, enemy.y, getX(), getY()) - (Math.PI / 2.0 - attackAngle), -1, dist);
                int dir = myLastOrbitDir;
                if (enemy.estGunHeat <= 0.45) {
                    double cwEndX = getX() + Math.sin(angCW) * 80.0;
                    double cwEndY = getY() + Math.cos(angCW) * 80.0;
                    double ccwEndX = getX() + Math.sin(angCCW) * 80.0;
                    double ccwEndY = getY() + Math.cos(angCCW) * 80.0;
                    double rCW = cornerRisk(cwEndX, cwEndY);
                    double rCCW = cornerRisk(ccwEndX, ccwEndY);
                    if (dir == 1 && rCW > rCCW + 0.25) dir = -1;
                    else if (dir == -1 && rCCW > rCW + 0.25) dir = 1;
                }
                setBackAsFront(dir == 1 ? angCW : angCCW, 8.0);
            }
            return;
        }

        EnemyWave wave1 = surfable.get(0);
        EnemyWave wave2 = (surfable.size() > 1) ? surfable.get(1) : null;
        EnemyWave wave3 = (surfable.size() > 2) ? surfable.get(2) : null;
        EnemyModel ownerModel = enemyModels.get(wave1.ownerName);
        double idealDist = compute1v1IdealDist(ownerModel);

        SimState start = new SimState(getX(), getY(), getHeadingRadians(), getVelocity(), time);

        // Expanded 25-option smooth orbital surfing suite (dynamic safe-pocket stops & mid-wave reversals!)
        SimResult resCCW = evaluateSurfOption(start, wave1, wave2, wave3, -1, 8.0, 0.0, 999, 999, idealDist, true);
        SimResult resCW = evaluateSurfOption(start, wave1, wave2, wave3, 1, 8.0, 0.0, 999, 999, idealDist, true);
        int bestTickCCW = findBestDangerTickOnPath(resCCW.path, wave1);
        int bestTickCW = findBestDangerTickOnPath(resCW.path, wave1);
        double distToW1 = Point2D.distance(wave1.fireX, wave1.fireY, start.x, start.y);
        int tth = (int) Math.max(1.0, (distToW1 - (time - wave1.fireTime) * wave1.bulletSpeed) / wave1.bulletSpeed);

        final int MAX_OPTS = 30;
        int[] dirs = new int[MAX_OPTS];
        double[] speeds = new double[MAX_OPTS];
        double[] dives = new double[MAX_OPTS];
        int[] stopAfter = new int[MAX_OPTS];
        int[] revAfter = new int[MAX_OPTS];
        int numOpts = 0;

        // 0: CCW Full (8.0), 1: CW Full (8.0), 2: STOP (0.0)
        dirs[numOpts] = -1; speeds[numOpts] = 8.0; dives[numOpts] = 0.0; stopAfter[numOpts] = 999; revAfter[numOpts] = 999; numOpts++;
        dirs[numOpts] =  1; speeds[numOpts] = 8.0; dives[numOpts] = 0.0; stopAfter[numOpts] = 999; revAfter[numOpts] = 999; numOpts++;
        dirs[numOpts] =  0; speeds[numOpts] = 0.0; dives[numOpts] = 0.0; stopAfter[numOpts] =   0; revAfter[numOpts] = 999; numOpts++;

        // Dynamic safe-pocket stops along predicted orbital paths
        int dynCCW = Math.max(2, bestTickCCW - 3);
        int dynCW = Math.max(2, bestTickCW - 3);
        dirs[numOpts] = -1; speeds[numOpts] = 8.0; dives[numOpts] = 0.0; stopAfter[numOpts] = dynCCW; revAfter[numOpts] = 999; numOpts++;
        dirs[numOpts] =  1; speeds[numOpts] = 8.0; dives[numOpts] = 0.0; stopAfter[numOpts] = dynCW;  revAfter[numOpts] = 999; numOpts++;

        // Timed braking stops (3, 6, 10 ticks)
        int[] stopTicks = { 3, 6, 10 };
        for (int st : stopTicks) {
            if (st < tth) {
                if (st != dynCCW) { dirs[numOpts] = -1; speeds[numOpts] = 8.0; dives[numOpts] = 0.0; stopAfter[numOpts] = st; revAfter[numOpts] = 999; numOpts++; }
                if (st != dynCW)  { dirs[numOpts] =  1; speeds[numOpts] = 8.0; dives[numOpts] = 0.0; stopAfter[numOpts] = st; revAfter[numOpts] = 999; numOpts++; }
            }
        }
        // Intermediate speeds (±2, ±4, ±6)
        double[] midSpds = { 2.0, 4.0, 6.0 };
        for (double sp : midSpds) {
            dirs[numOpts] = -1; speeds[numOpts] = sp; dives[numOpts] = 0.0; stopAfter[numOpts] = 999; revAfter[numOpts] = 999; numOpts++;
            dirs[numOpts] =  1; speeds[numOpts] = sp; dives[numOpts] = 0.0; stopAfter[numOpts] = 999; revAfter[numOpts] = 999; numOpts++;
        }
        // Orbit dive-away (+0.22) and dive-in (-0.22)
        if (tth >= 6) {
            dirs[numOpts] = -1; speeds[numOpts] = 8.0; dives[numOpts] =  0.22; stopAfter[numOpts] = 999; revAfter[numOpts] = 999; numOpts++;
            dirs[numOpts] =  1; speeds[numOpts] = 8.0; dives[numOpts] =  0.22; stopAfter[numOpts] = 999; revAfter[numOpts] = 999; numOpts++;
            dirs[numOpts] = -1; speeds[numOpts] = 8.0; dives[numOpts] = -0.22; stopAfter[numOpts] = 999; revAfter[numOpts] = 999; numOpts++;
            dirs[numOpts] =  1; speeds[numOpts] = 8.0; dives[numOpts] = -0.22; stopAfter[numOpts] = 999; revAfter[numOpts] = 999; numOpts++;
        }
        // Mid-wave reversals at tth/2, tth/3, 2*tth/3
        if (tth >= 6) {
            int halfR = tth / 2;
            dirs[numOpts] = -1; speeds[numOpts] = 8.0; dives[numOpts] = 0.0; stopAfter[numOpts] = 999; revAfter[numOpts] = halfR; numOpts++;
            dirs[numOpts] =  1; speeds[numOpts] = 8.0; dives[numOpts] = 0.0; stopAfter[numOpts] = 999; revAfter[numOpts] = halfR; numOpts++;
        }
        if (tth >= 9) {
            int rev1 = tth / 3;
            int rev2 = (2 * tth) / 3;
            dirs[numOpts] = -1; speeds[numOpts] = 8.0; dives[numOpts] = 0.0; stopAfter[numOpts] = 999; revAfter[numOpts] = rev1; numOpts++;
            dirs[numOpts] =  1; speeds[numOpts] = 8.0; dives[numOpts] = 0.0; stopAfter[numOpts] = 999; revAfter[numOpts] = rev1; numOpts++;
            dirs[numOpts] = -1; speeds[numOpts] = 8.0; dives[numOpts] = 0.0; stopAfter[numOpts] = 999; revAfter[numOpts] = rev2; numOpts++;
            dirs[numOpts] =  1; speeds[numOpts] = 8.0; dives[numOpts] = 0.0; stopAfter[numOpts] = 999; revAfter[numOpts] = rev2; numOpts++;
        }

        SimResult[] results = new SimResult[numOpts];
        results[0] = resCCW;
        results[1] = resCW;
        int bestOpt = 0;
        double bestDanger = Double.POSITIVE_INFINITY;
        for (int i = 0; i < numOpts; i++) {
            if (i >= 2) {
                boolean rec = (i == 2);
                results[i] = evaluateSurfOption(
                        start, wave1, wave2, wave3,
                        dirs[i], speeds[i], dives[i], stopAfter[i], revAfter[i], idealDist, rec
                );
            }
            // Gentle inertia bonus prevents tick-to-tick flicker on near-tied directions
            double persist = 1.0;
            if (i == 0 && last1v1SurfOpt == -1) persist = 0.985;
            else if (i == 1 && last1v1SurfOpt == 1) persist = 0.985;
            else if (i == 2 && last1v1SurfOpt == 0) persist = 0.985;
            double sc = results[i].danger * persist;
            if (sc < bestDanger) {
                bestDanger = sc;
                bestOpt = i;
            }
        }
        last1v1SurfOpt = dirs[bestOpt];

        debugPathCCW = results[0].path;
        debugPathCW = results[1].path;
        debugPathStop = results[2].path;
        SimResult bestRes = results[bestOpt];
        if (bestRes.path == null) {
            bestRes = evaluateSurfOption(
                    start, wave1, wave2, wave3,
                    dirs[bestOpt], speeds[bestOpt], dives[bestOpt], stopAfter[bestOpt], revAfter[bestOpt], idealDist, true
            );
        }
        // Save winning Wave-1 endpoint & GF range for Active Bullet Shadowing
        lastPlannedWave1 = wave1;
        if (bestRes.path != null && !bestRes.path.isEmpty()) {
            Point2D.Double endPt = bestRes.path.get(bestRes.path.size() - 1);
            lastPlannedWave1EndX = endPt.x;
            lastPlannedWave1EndY = endPt.y;
            double endDist = Math.max(36.0, Point2D.distance(wave1.fireX, wave1.fireY, endPt.x, endPt.y));
            double endGF = computeGuessFactor(wave1, endPt.x, endPt.y);
            double endHW = Math.atan(19.0 / endDist) / Math.max(0.06, 0.5 * (wave1.meaFwd + wave1.meaRev));
            lastPlannedWave1MinGF = clamp(endGF - endHW, -1.0, 1.0);
            lastPlannedWave1MaxGF = clamp(endGF + endHW, -1.0, 1.0);
        }
        debugPathBest = (bestRes.path != null) ? bestRes.path : new ArrayList<>();
        if (bestOpt == 2) debugChosenBranch = 0;
        else if (dirs[bestOpt] < 0) debugChosenBranch = -1;
        else debugChosenBranch = 1;

        // Execute the winning maneuver with exact sim-to-real parity!
        if (bestOpt == 2) {
            double absBearing = absoluteBearing(wave1.fireX, wave1.fireY, getX(), getY());
            double dist = Point2D.distance(wave1.fireX, wave1.fireY, getX(), getY());
            double perp = wallSmoothing(getX(), getY(), absBearing + myLastOrbitDir * Math.PI / 2.0, myLastOrbitDir, dist);
            setBackAsFront(perp, 0.0);
        } else {
            double moveAngle = computeSurfAngle(getX(), getY(), wave1, dirs[bestOpt], idealDist, dives[bestOpt]);
            setBackAsFront(moveAngle, speeds[bestOpt]);
        }
    }

    private List<EnemyWave> getSurfableWaves(long time) {
        List<EnemyWave> list = new ArrayList<>();
        double myX = getX();
        double myY = getY();
        for (EnemyWave w : enemyWaves) {
            double dist = Point2D.distance(w.fireX, w.fireY, myX, myY);
            double traveled = (time - w.fireTime) * w.bulletSpeed;
            if ((dist - traveled) / w.bulletSpeed > 1.0) {
                list.add(w);
            }
        }
        list.sort(Comparator.comparingDouble(w -> {
            double dist = Point2D.distance(w.fireX, w.fireY, myX, myY);
            double traveled = (time - w.fireTime) * w.bulletSpeed;
            return (dist - traveled) / w.bulletSpeed;
        }));
        return list;
    }

    /** Finds the tick index along a simulated orbital arc with the lowest Wave-1 danger. */
    private int findBestDangerTickOnPath(List<Point2D.Double> path, EnemyWave wave) {
        if (path == null || path.size() < 6) return 6;
        int bestTick = 6;
        double bestD = Double.POSITIVE_INFINITY;
        double avgMea = Math.max(0.06, 0.5 * (wave.meaFwd + wave.meaRev));
        int hi = path.size() - 2;
        for (int i = 3; i <= hi; i++) {
            Point2D.Double p = path.get(i);
            double dist = Math.max(36.0, Point2D.distance(wave.fireX, wave.fireY, p.x, p.y));
            double gf = computeGuessFactor(wave, p.x, p.y);
            double hw = Math.atan(18.0 / dist) / avgMea;
            double d = integrateWaveDanger(wave, clamp(gf - hw, -1.0, 1.0), clamp(gf + hw, -1.0, 1.0));
            if (d < bestD) {
                bestD = d;
                bestTick = i;
            }
        }
        return bestTick;
    }

    private SimResult evaluateSurfOption(
            SimState start, EnemyWave wave1, EnemyWave wave2, EnemyWave wave3,
            int dir, double maxSpeed, double diveOffset, int stopAfterTicks, int reverseAfterTicks,
            double idealDist, boolean recordPath
    ) {
        SimState cur = start.copy();
        List<Point2D.Double> path = recordPath ? new ArrayList<>() : null;
        if (recordPath) path.add(new Point2D.Double(cur.x, cur.y));

        double startDistToOrigin = Point2D.distance(wave1.fireX, wave1.fireY, start.x, start.y);
        double[] boxOff = new double[]{Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY};
        boolean intersected = false;
        SimState crossState = null;
        double minDistToWaveOrigin = Double.POSITIVE_INFINITY;
        double minHeadOnDist = Double.POSITIVE_INFINITY;
        double wallPenalty = 0.0;

        for (int step = 0; step < 90; step++) {
            double desiredSpeed;
            double desiredAngle;
            if (dir == 0 || step >= stopAfterTicks) {
                desiredAngle = cur.heading;
                desiredSpeed = 0.0;
            } else {
                int effDir = (step >= reverseAfterTicks) ? -dir : dir;
                desiredAngle = computeSurfAngle(cur.x, cur.y, wave1, effDir, idealDist, diveOffset);
                desiredSpeed = maxSpeed;
            }

            double prevV = cur.velocity;
            stepPhysics(cur, desiredAngle, desiredSpeed);
            if (cur.x <= WALL_MARGIN + 0.01 || cur.x >= bfWidth - WALL_MARGIN - 0.01
                    || cur.y <= WALL_MARGIN + 0.01 || cur.y >= bfHeight - WALL_MARGIN - 0.01) {
                if (Math.abs(prevV) > 2.0) {
                    wallPenalty += 0.008 + Math.max(0.0, Math.abs(prevV) - 2.0) * 0.004;
                }
            }
            if (recordPath) path.add(new Point2D.Double(cur.x, cur.y));

            double prevRadius = (cur.time - 1 - wave1.fireTime) * wave1.bulletSpeed;
            double waveRadius = (cur.time - wave1.fireTime) * wave1.bulletSpeed;
            double dist = Point2D.distance(wave1.fireX, wave1.fireY, cur.x, cur.y);
            minDistToWaveOrigin = Math.min(minDistToWaveOrigin, dist);

            if (crossState == null && waveRadius >= dist) {
                crossState = cur.copy();
            }

            // Track exact distance to the head-on bullet (GF = 0) along directAngle
            double hoX = wave1.fireX + Math.sin(wave1.directAngle) * waveRadius;
            double hoY = wave1.fireY + Math.cos(wave1.directAngle) * waveRadius;
            double hoDist = Point2D.distance(hoX, hoY, cur.x, cur.y);
            if (hoDist < minHeadOnDist) {
                minHeadOnDist = hoDist;
            }

            // Exact 4-edge 36x36 bounding-box vs wave-annulus intersection
            if (waveRadius >= dist - 26.0 && prevRadius <= dist + 26.0) {
                if (updateBoxWaveInterval(cur.x, cur.y, wave1.fireX, wave1.fireY, prevRadius, waveRadius, wave1.directAngle, boxOff)) {
                    intersected = true;
                }
            }

            if (prevRadius > dist + 26.0) {
                break;
            }
        }
        if (crossState == null) crossState = cur;

        double minGF, maxGF;
        if (intersected && boxOff[0] <= boxOff[1]) {
            double gfA = offsetToGF(boxOff[0], wave1.orbitDir, wave1.meaFwd, wave1.meaRev);
            double gfB = offsetToGF(boxOff[1], wave1.orbitDir, wave1.meaFwd, wave1.meaRev);
            minGF = Math.min(gfA, gfB);
            maxGF = Math.max(gfA, gfB);
        } else {
            double gf = computeGuessFactor(wave1, cur.x, cur.y);
            double avgMea = Math.max(0.06, 0.5 * (wave1.meaFwd + wave1.meaRev));
            double halfBotGF = Math.atan(18.0 / Math.max(36.0, minDistToWaveOrigin)) / avgMea;
            minGF = clamp(gf - halfBotGF, -1.0, 1.0);
            maxGF = clamp(gf + halfBotGF, -1.0, 1.0);
        }

        // O(1) prefix-sum continuous integration across [minGF, maxGF], with exact shadow & passed-air subtraction!
        double wave1Danger = integrateWaveDanger(wave1, minGF, maxGF);

        // Gentle slow-arrival tie-breaker ONLY when Wave 2 is absent (when Wave 2 exists, exact 5-branch sim prices stop cost!)
        double endAbsV = Math.abs(crossState.velocity);
        if (wave2 == null && endAbsV < 3.5) {
            double slowFrac = (3.5 - endAbsV) / 3.5;
            wave1Danger *= (1.0 + 0.08 * slowFrac);
        }

        // Explicit Head-On bullet clearance penalty ONLY on true Head-On spikes (> 0.095, e.g., sample.Walls / R1 prior!)
        // Never restrict GF=0 crossings against adaptive Anti-Surfers where MID_BIN is near uniform (~0.025-0.06)!
        if (minHeadOnDist < 34.0 && wave1.dangerBins[MID_BIN] > 0.095) {
            double hoProx = (34.0 - minHeadOnDist) / 34.0;
            wave1Danger += wave1.dangerBins[MID_BIN] * (3.2 * hoProx * hoProx + 1.1);
        }

        // Pure danger-first Wave-1 scoring + gentle positional tie-breaking (no additive floor!)
        double endDistToOrigin = Math.max(110.0, Point2D.distance(wave1.fireX, wave1.fireY, crossState.x, crossState.y));
        double pDmg = 4.0 * wave1.bulletPower + (wave1.bulletPower > 1.0 ? 2.0 * (wave1.bulletPower - 1.0) : 0.0);
        double distPen = (endDistToOrigin < 260.0) ? (1.0 + ((260.0 - endDistToOrigin) / 260.0) * 0.45) : 1.0;
        double distRatioMult = clamp(1.0 + 0.16 * (startDistToOrigin / endDistToOrigin - 1.0), 0.90, 1.16);
        double cornerX = Math.min(crossState.x - WALL_MARGIN, bfWidth - WALL_MARGIN - crossState.x);
        double cornerY = Math.min(crossState.y - WALL_MARGIN, bfHeight - WALL_MARGIN - crossState.y);
        double cornerMult = (cornerX < 65.0 && cornerY < 65.0) ? 1.24 : 1.0;
        double myWallFree = estimateWallFreedom(wave1.fireX, wave1.fireY, crossState.x, crossState.y, wave1.bulletSpeed);
        double enWallFree = estimateWallFreedom(crossState.x, crossState.y, wave1.fireX, wave1.fireY, wave1.bulletSpeed);
        double wallTie = 1.0 + 0.10 * clamp(enWallFree / Math.max(0.30, myWallFree) - 1.0, -0.35, 0.70);

        double stallPenalty = (wave2 == null && endAbsV < 3.0) ? ((3.0 - endAbsV) / 3.0) * 0.002 : 0.0;
        double totalDanger = wave1Danger * (pDmg / 10.0) * distPen * distRatioMult * cornerMult * wallTie + stallPenalty + wallPenalty;

        // 5-branch 2nd-wave lookahead starting at EXACT Wave-1 crossing tick (crossState) + true Wave-3 physics!
        if (wave2 != null) {
            int[] d2Dirs = { -1, 1, 0, -1, 1 };
            double[] d2Spds = { 8.0, 8.0, 0.0, 4.0, 4.0 };
            double bestW2 = Double.POSITIVE_INFINITY;
            SimState bestW2End = null;
            for (int k = 0; k < 5; k++) {
                SimResult r2 = evaluateSurfOption(crossState, wave2, null, null, d2Dirs[k], d2Spds[k], 0.0, 999, 999, idealDist, false);
                if (r2.danger < bestW2) {
                    bestW2 = r2.danger;
                    bestW2End = r2.endState;
                }
            }
            totalDanger += 0.80 * bestW2;
            if (wave3 != null && bestW2End != null) {
                SimResult r3L = evaluateSurfOption(bestW2End, wave3, null, null, -1, 8.0, 0.0, 999, 999, idealDist, false);
                SimResult r3R = evaluateSurfOption(bestW2End, wave3, null, null, 1, 8.0, 0.0, 999, 999, idealDist, false);
                totalDanger += 0.50 * Math.min(r3L.danger, r3R.danger);
            }
        }

        return new SimResult(totalDanger, path, crossState);
    }

    /** Exact 4-edge 36x36 bounding-box vs wave-annulus [prevR, curR] angular intersection. */
    private static boolean updateBoxWaveInterval(
            double px, double py, double fx, double fy,
            double prevR, double curR, double directAngle, double[] minMax
    ) {
        double minOff = minMax[0];
        double maxOff = minMax[1];
        boolean hit = false;

        double xMin = px - 18.0;
        double xMax = px + 18.0;
        double yMin = py - 18.0;
        double yMax = py + 18.0;

        // 1) Check all 4 box corners inside the annulus [prevR, curR]
        for (int sx = -1; sx <= 1; sx += 2) {
            double cx = (sx < 0) ? xMin : xMax;
            double dx = cx - fx;
            for (int sy = -1; sy <= 1; sy += 2) {
                double cy = (sy < 0) ? yMin : yMax;
                double dy = cy - fy;
                double d = Math.hypot(dx, dy);
                if (d >= prevR - 1e-6 && d <= curR + 1e-6) {
                    double off = Utils.normalRelativeAngle(Math.atan2(dx, dy) - directAngle);
                    if (off < minOff) minOff = off;
                    if (off > maxOff) maxOff = off;
                    hit = true;
                }
            }
        }

        // 2) Check both circles (curR and prevR) intersecting all 4 box edges
        for (int pass = 0; pass < 2; pass++) {
            double r = (pass == 0) ? curR : prevR;
            if (r <= 0.0) continue;
            double rSq = r * r;
            for (int e = 0; e < 2; e++) {
                double xEdge = (e == 0) ? xMin : xMax;
                double dx = xEdge - fx;
                double rem = rSq - dx * dx;
                if (rem >= 0.0) {
                    double sy = Math.sqrt(rem);
                    for (int s = -1; s <= 1; s += 2) {
                        double cy = fy + s * sy;
                        if (cy >= yMin - 1e-6 && cy <= yMax + 1e-6) {
                            double off = Utils.normalRelativeAngle(Math.atan2(dx, cy - fy) - directAngle);
                            if (off < minOff) minOff = off;
                            if (off > maxOff) maxOff = off;
                            hit = true;
                        }
                    }
                }
                double yEdge = (e == 0) ? yMin : yMax;
                double dy = yEdge - fy;
                rem = rSq - dy * dy;
                if (rem >= 0.0) {
                    double sx = Math.sqrt(rem);
                    for (int s = -1; s <= 1; s += 2) {
                        double cx = fx + s * sx;
                        if (cx >= xMin - 1e-6 && cx <= xMax + 1e-6) {
                            double off = Utils.normalRelativeAngle(Math.atan2(cx - fx, dy) - directAngle);
                            if (off < minOff) minOff = off;
                            if (off > maxOff) maxOff = off;
                            hit = true;
                        }
                    }
                }
            }
        }

        if (hit) {
            minMax[0] = minOff;
            minMax[1] = maxOff;
        }
        return hit;
    }

    /** Precomputes O(1) prefix sums for continuous sub-bin wave danger queries! */
    private static void rebuildWaveDangerPrefix(EnemyWave w) {
        if (w == null || w.dangerBins == null) return;
        double[] pref = w.dangerPrefix;
        pref[0] = 0.0;
        double maxV = 1e-6;
        for (int b = 0; b < NUM_BINS; b++) {
            double v = w.dangerBins[b];
            if (v > maxV) maxV = v;
            pref[b + 1] = pref[b] + v;
        }
        w.maxDangerBin = maxV;
        w.prefixReady = true;
    }

    private static double prefixAtGF(double[] pref, double gf) {
        double u = clamp((gf + 1.0) * 0.5 * (NUM_BINS - 1) + 0.5, 0.0, NUM_BINS);
        int idx = Math.min(NUM_BINS - 1, (int) u);
        double frac = u - idx;
        return pref[idx] + frac * (pref[idx + 1] - pref[idx]);
    }

    /** Fast non-iterative wall freedom ratio in (0, 1]: higher = larger escape angle. */
    private double estimateWallFreedom(double srcX, double srcY, double tgtX, double tgtY, double bulletSpeed) {
        double dist = Math.max(40.0, Point2D.distance(srcX, srcY, tgtX, tgtY));
        double absB = absoluteBearing(srcX, srcY, tgtX, tgtY);
        double maxEsc = Math.asin(Math.min(1.0, 8.0 / Math.max(11.0, bulletSpeed)));
        double fwd = computeOrbitalWallDistance(srcX, srcY, dist, absB, 1, maxEsc);
        double rev = computeOrbitalWallDistance(srcX, srcY, dist, absB, -1, maxEsc);
        return clamp(0.5 * (Math.min(1.0, fwd) + Math.min(1.0, rev)), 0.25, 1.0);
    }

    private double computeSurfAngle(double x, double y, EnemyWave wave, int dir, double idealDist, double diveOffset) {
        double absBearing = absoluteBearing(wave.fireX, wave.fireY, x, y);
        double dist = Point2D.distance(wave.fireX, wave.fireY, x, y);
        // absBearing points AWAY from enemy, so subtracting positive attackAngle moves further away!
        double attackAngle = clamp((idealDist - dist) / 420.0 + diveOffset, -0.20, 0.65);
        double desired = absBearing + dir * (Math.PI / 2.0 - attackAngle);
        return wallSmoothing(x, y, desired, dir, dist);
    }

    /** O(1) continuous sub-bin prefix-sum integration across [minGF, maxGF], with exact shadow & passed-air subtraction! */
    private double integrateWaveDanger(EnemyWave w, double minGF, double maxGF) {
        if (!w.prefixReady) rebuildWaveDangerPrefix(w);
        double lo = Math.min(minGF, maxGF);
        double hi = Math.max(minGF, maxGF);
        if (hi - lo < 1e-6) {
            double c = lo;
            lo = clamp(c - 0.01, -1.0, 1.0);
            hi = clamp(c + 0.01, -1.0, 1.0);
        }
        double[] pref = w.dangerPrefix;
        double sum = Math.max(0.0, prefixAtGF(pref, hi) - prefixAtGF(pref, lo));

        // Subtract already-passed wave angles that swept past us without hitting!
        if (w.hasPassed && w.passedMaxGF > w.passedMinGF) {
            double pLo = Math.max(lo, w.passedMinGF);
            double pHi = Math.min(hi, w.passedMaxGF);
            if (pHi > pLo) {
                sum -= Math.max(0.0, prefixAtGF(pref, pHi) - prefixAtGF(pref, pLo));
            }
        }
        // Subtract exact bullet-shadow overlap (0.95 discount)
        for (double[] sh : w.shadows) {
            double sLo = Math.max(lo, sh[0]);
            double sHi = Math.min(hi, sh[1]);
            if (sHi > sLo) {
                sum -= 0.95 * Math.max(0.0, prefixAtGF(pref, sHi) - prefixAtGF(pref, sLo));
            }
        }
        return Math.max(0.0, sum);
    }

    // -------------------------------------------------------------------------
    // MELEE MOVEMENT: 2-DEPTH WAVE-DRIVEN PERIMETER SURFER + HUMAN-SHIELD SHADOWS
    // + CROSS-BOT GUN LEARNING + ANTI-PIF FLATTENER + ZERO WALL COLLISIONS!
    // -------------------------------------------------------------------------
    private void doMeleeMovement(long time) {
        double myX = getX();
        double myY = getY();
        double myH = getHeadingRadians();
        double myV = getVelocity();
        double myE = Math.max(1.0, getEnergy());
        int othersNow = getOthers();
        debugPathCW.clear();
        debugPathCCW.clear();
        debugPathStop.clear();
        debugPathBest.clear();

        List<EnemyState> aliveList = new ArrayList<>();
        EnemyState closest = null;
        double closestDist = Double.POSITIVE_INFINITY;
        for (EnemyState st : enemies.values()) {
            if (!st.alive) continue;
            st.aggroBoost *= 0.996;
            aliveList.add(st);
            double d = Point2D.distance(myX, myY, st.x, st.y);
            if (d < closestDist) {
                closestDist = d;
                closest = st;
            }
        }
        if (aliveList.isEmpty()) return;

        final int nEn = aliveList.size();
        final double[] ex0 = new double[nEn];
        final double[] ey0 = new double[nEn];
        final double[] ex4 = new double[nEn];
        final double[] ey4 = new double[nEn];
        final double[] eRat = new double[nEn];
        final double[] eOtherThreat = new double[nEn];
        final double[] eMinOtherDist = new double[nEn];
        final double[] eAggro = new double[nEn];
        for (int i = 0; i < nEn; i++) {
            EnemyState st = aliveList.get(i);
            ex0[i] = st.x;
            ey0[i] = st.y;
            ex4[i] = clamp(st.x + Math.sin(st.heading) * st.velocity * 4.0, WALL_MARGIN, bfWidth - WALL_MARGIN);
            ey4[i] = clamp(st.y + Math.cos(st.heading) * st.velocity * 4.0, WALL_MARGIN, bfHeight - WALL_MARGIN);
            eRat[i] = clamp(st.energy / myE, 0.25, 4.0);
            eAggro[i] = 1.0 + st.aggroBoost;
        }
        for (int i = 0; i < nEn; i++) {
            double oThreat = 0.0;
            double minOD = 1500.0;
            for (int j = 0; j < nEn; j++) {
                if (i == j) continue;
                double dSq = Point2D.distanceSq(ex0[i], ey0[i], ex0[j], ey0[j]);
                oThreat += 1.0 / Math.max(1600.0, dSq);
                double d = Math.sqrt(dSq);
                if (d < minOD) minOD = d;
            }
            eOtherThreat[i] = oThreat;
            eMinOtherDist[i] = minOD;
            aliveList.get(i).otherThreat = oThreat;
            aliveList.get(i).minOtherDist = minOD;
        }

        // 1) Gather active real incoming melee waves within earliestArrival + 50 ticks (catches 550+px snipers cleanly!)
        List<EnemyWave> activeWaves = new ArrayList<>();
        double earliestArrival = Double.POSITIVE_INFINITY;
        for (EnemyWave w : enemyWaves) {
            if (!w.isMeleeWave) continue;
            double d = Point2D.distance(w.fireX, w.fireY, myX, myY);
            double arr = (d - (time - w.fireTime) * w.bulletSpeed) / w.bulletSpeed;
            if (arr > -1.5 && arr < 120.0) {
                if (arr < earliestArrival) earliestArrival = arr;
                double minOD = d;
                for (int i = 0; i < nEn; i++) {
                    if (aliveList.get(i).name.equals(w.ownerName)) continue;
                    double doD = Point2D.distance(w.fireX, w.fireY, ex0[i], ey0[i]);
                    if (doD < minOD) minOD = doD;
                }
                double rat = minOD / Math.max(1.0, d);
                double fl = (d < 420.0) ? 0.60 : 0.48;
                w.meleeTargetLikelihood = Math.max(w.meleeTargetLikelihood, clamp(rat * rat, fl, 1.0));
                activeWaves.add(w);
            }
        }
        final double cutoffArrival = earliestArrival + 50.0;
        activeWaves.removeIf(w -> {
            double d = Point2D.distance(w.fireX, w.fireY, myX, myY);
            double arr = (d - (time - w.fireTime) * w.bulletSpeed) / w.bulletSpeed;
            return arr > cutoffArrival;
        });
        activeWaves.sort(Comparator.comparingDouble(w -> {
            double d = Point2D.distance(w.fireX, w.fireY, myX, myY);
            return (d - (time - w.fireTime) * w.bulletSpeed) / w.bulletSpeed;
        }));
        if (activeWaves.size() > 10) {
            activeWaves = activeWaves.subList(0, 10);
        }

        List<EnemyWave> ghostWaves = new ArrayList<>(4);
        for (int i = 0; i < nEn; i++) {
            EnemyState e = aliveList.get(i);
            double dToMe = Point2D.distance(e.x, e.y, myX, myY);
            if (dToMe < eMinOtherDist[i] * 1.20 && e.estGunHeat <= 0.25 && e.energy > 0.2) {
                EnemyWave ghost = new EnemyWave();
                ghost.ownerName = e.name;
                ghost.fireX = e.x;
                ghost.fireY = e.y;
                ghost.fireTime = time + (long) Math.ceil(Math.max(0.0, e.estGunHeat) / 0.1);
                ghost.bulletPower = clamp(1300.0 / Math.max(120.0, dToMe), 1.3, 2.999);
                ghost.bulletSpeed = 20.0 - 3.0 * ghost.bulletPower;
                ghost.bulletDamage = 4.0 * ghost.bulletPower + (ghost.bulletPower > 1.0 ? 2.0 * (ghost.bulletPower - 1.0) : 0.0);
                ghost.directAngle = absoluteBearing(e.x, e.y, myX, myY);
                ghost.meleeAngHO = ghost.directAngle;
                double ft = dToMe / Math.max(11.0, ghost.bulletSpeed);
                double lx = clamp(myX + Math.sin(myH) * myV * ft, WALL_MARGIN, bfWidth - WALL_MARGIN);
                double ly = clamp(myY + Math.cos(myH) * myV * ft, WALL_MARGIN, bfHeight - WALL_MARGIN);
                ghost.meleeAngLin = absoluteBearing(e.x, e.y, lx, ly);
                ghost.meleeAngCirc = ghost.meleeAngLin;
                ghost.orbitDir = (myLastOrbitDir != 0) ? myLastOrbitDir : 1;
                ghost.maxEscapeAngle = Math.asin(8.0 / ghost.bulletSpeed);
                ghost.meaFwd = ghost.maxEscapeAngle;
                ghost.meaRev = ghost.maxEscapeAngle;
                ghost.meleeTargetLikelihood = 0.50;
                ghost.isMeleeWave = true;
                ghost.initShadows();
                ghostWaves.add(ghost);
                if (ghostWaves.size() >= 4) break;
            }
        }
        if (activeWaves.isEmpty() && !ghostWaves.isEmpty()) {
            activeWaves.addAll(ghostWaves);
            ghostWaves.clear();
        }

        EnemyModel[] waveModels = new EnemyModel[activeWaves.size()];
        double totalWaveDamage = 0.0;
        for (int wi = 0; wi < activeWaves.size(); wi++) {
            EnemyWave w = activeWaves.get(wi);
            waveModels[wi] = enemyModels.get(w.ownerName);
            totalWaveDamage += w.bulletDamage * Math.max(0.45, w.meleeTargetLikelihood);
        }

        // 2) High-Speed Zero-Stop Perimeter + Closest-Escape Candidate Generator (24px wall cushion, zero wall hits!)
        final double candMargin = 24.0;
        double curTravelH = (myV >= 0.0) ? myH : Utils.normalAbsoluteAngle(myH + Math.PI);
        double absVNow = Math.abs(myV);
        double myEdgeDist = Math.min(Math.min(myX, bfWidth - myX), Math.min(myY, bfHeight - myY));
        List<Point2D.Double> candidates = new ArrayList<>(30);
        if (mrmTarget != null && isInsideSafeMeleeField(mrmTarget.x, mrmTarget.y, candMargin)
                && Point2D.distance(myX, myY, mrmTarget.x, mrmTarget.y) > 26.0) {
            candidates.add(mrmTarget);
        }

        boolean nearWall150 = addRoundedWallSlidePoints(candidates, myX, myY, 150.0, 140.0, candMargin, true);
        if (nearWall150) {
            addRoundedWallSlidePoints(candidates, myX, myY, candMargin, 140.0, candMargin, false);
        }
        // Whenever inside the central kill-box (>145px from nearest wall), add direct Perimeter Escape Highways!
        if (myEdgeDist > 145.0) {
            double nearWX = (myX < bfWidth * 0.5) ? candMargin : (bfWidth - candMargin);
            double nearWY = (myY < bfHeight * 0.5) ? candMargin : (bfHeight - candMargin);
            double dxW = nearWX - myX;
            double dyW = nearWY - myY;
            addUniqueCandidate(candidates, clampMeleePoint(myX + clamp(dxW, -240.0, 240.0), myY, candMargin), 20.0);
            addUniqueCandidate(candidates, clampMeleePoint(myX, myY + clamp(dyW, -240.0, 240.0), candMargin), 20.0);
            double cAng = Math.atan2(dxW, dyW);
            addUniqueCandidate(candidates, clampMeleePoint(myX + Math.sin(cAng) * 240.0,
                    myY + Math.cos(cAng) * 240.0, candMargin), 20.0);
        }
        addUniqueCandidate(candidates, computeScalarCornerAntiGravPoint(myX, myY, aliveList), 20.0);

        double moveDirSign = (myV >= 0.0) ? 1.0 : -1.0;
        double baseH = myH + (moveDirSign < 0 ? Math.PI : 0.0);
        if (myEdgeDist <= 145.0) {
            // Already on the perimeter: keep crisp wall-glide options without spraying interior [150+] points!
            addUniqueCandidate(candidates, clampMeleePoint(myX + Math.sin(baseH) * 165.0, myY + Math.cos(baseH) * 165.0, candMargin), 20.0);
            addUniqueCandidate(candidates, clampMeleePoint(myX - Math.sin(baseH) * 165.0, myY - Math.cos(baseH) * 165.0, candMargin), 20.0);
            if (closest != null && closestDist < 360.0) {
                double cBear = absoluteBearing(closest.x, closest.y, myX, myY);
                addUniqueCandidate(candidates, clampMeleePoint(myX + Math.sin(cBear) * 245.0,
                        myY + Math.cos(cBear) * 245.0, candMargin), 20.0);
                addUniqueCandidate(candidates, clampMeleePoint(myX + Math.sin(cBear + Math.PI * 0.5) * 195.0,
                        myY + Math.cos(cBear + Math.PI * 0.5) * 195.0, candMargin), 20.0);
                addUniqueCandidate(candidates, clampMeleePoint(myX + Math.sin(cBear - Math.PI * 0.5) * 195.0,
                        myY + Math.cos(cBear - Math.PI * 0.5) * 195.0, candMargin), 20.0);
            }
        } else {
            // In the interior kill-box: full 4-way local + 6-point compass + closest escape to evacuate cleanly to the safest wall!
            double[] localOffsets = {0.0, Math.PI, Math.PI * 0.5, -Math.PI * 0.5};
            for (double off : localOffsets) {
                double ang = baseH + off;
                addUniqueCandidate(candidates, clampMeleePoint(myX + Math.sin(ang) * 165.0, myY + Math.cos(ang) * 165.0, candMargin), 20.0);
            }
            double ringR = (othersNow >= 5 && closestDist < 420.0) ? 260.0 : clamp(closestDist * 0.80, 160.0, 255.0);
            for (int i = 0; i < 6; i++) {
                double ang = (2.0 * Math.PI * i) / 6.0;
                addUniqueCandidate(candidates, clampMeleePoint(myX + Math.sin(ang) * ringR, myY + Math.cos(ang) * ringR, candMargin), 22.0);
            }
            if (closest != null) {
                double cBear = absoluteBearing(closest.x, closest.y, myX, myY);
                addUniqueCandidate(candidates, clampMeleePoint(myX + Math.sin(cBear) * 245.0,
                        myY + Math.cos(cBear) * 245.0, candMargin), 20.0);
                addUniqueCandidate(candidates, clampMeleePoint(myX + Math.sin(cBear + Math.PI * 0.5) * 195.0,
                        myY + Math.cos(cBear + Math.PI * 0.5) * 195.0, candMargin), 20.0);
                addUniqueCandidate(candidates, clampMeleePoint(myX + Math.sin(cBear - Math.PI * 0.5) * 195.0,
                        myY + Math.cos(cBear - Math.PI * 0.5) * 195.0, candMargin), 20.0);
            }
        }
        if (cachedRandCand == null || (time - cachedRandTime) >= 7
                || Point2D.distance(myX, myY, cachedRandCand.x, cachedRandCand.y) < 55.0) {
            double randR = clamp(160.0 + Math.random() * 230.0, 160.0, Math.max(160.0, closestDist));
            double randA = Math.random() * 2.0 * Math.PI;
            double rx = clamp(myX + Math.sin(randA) * randR, candMargin, bfWidth - candMargin);
            double ry = clamp(myY + Math.cos(randA) * randR, candMargin, bfHeight - candMargin);
            // When already on the perimeter, keep the random escape candidate within the perimeter band instead of jumping into [150+]!
            if (myEdgeDist <= 145.0) {
                double rEdgeX = Math.min(rx, bfWidth - rx);
                double rEdgeY = Math.min(ry, bfHeight - ry);
                if (rEdgeX > 140.0 && rEdgeY > 140.0) {
                    if (rEdgeX <= rEdgeY) rx = (rx < bfWidth * 0.5) ? 65.0 : (bfWidth - 65.0);
                    else ry = (ry < bfHeight * 0.5) ? 65.0 : (bfHeight - 65.0);
                }
            }
            cachedRandCand = new Point2D.Double(rx, ry);
            cachedRandTime = time;
        }
        addUniqueCandidate(candidates, cachedRandCand, 20.0);

        // 3) 2-Depth Wave-Driven Branch-and-Bound Tree Search with Anti-Thrash Momentum Commitment!
        final double maxCornerDist = Math.hypot(bfWidth * 0.5, bfHeight * 0.5);
        final double crowdScale = clamp((othersNow - 1) / 4.0, 0.25, 1.0);
        final double surroundWeight = (othersNow == 2) ? 0.55 : (0.20 * crowdScale);

        double startPosRisk = Math.max(1e-12, computeEnhancedMeleePosRisk(
                myX, myY, ex0, ey0, ex4, ey4, eRat, eOtherThreat, eMinOtherDist, eAggro, nEn,
                false, maxCornerDist, crowdScale, surroundWeight, othersNow));
        SimState start = new SimState(myX, myY, myH, myV, time);

        lastMrmCandidates.clear();
        List<MeleeLegResult> depth1Results = new ArrayList<>(candidates.size());
        for (Point2D.Double cand : candidates) {
            MeleeLegResult leg1 = simulateMeleeLegV2(
                    start, cand.x, cand.y, startPosRisk, aliveList,
                    ex0, ey0, ex4, ey4, eRat, eOtherThreat, eMinOtherDist, eAggro, nEn,
                    maxCornerDist, crowdScale, surroundWeight, othersNow,
                    activeWaves, ghostWaves, waveModels, totalWaveDamage, 0, null, true, true
            );
            // Smooth anti-thrash hysteresis cuts Vel[2.5-6.5] reversal damage while keeping wave dodging crisp!
            if (time >= 14) {
                boolean isCurrentGoal = (mrmTarget != null && cand.distance(mrmTarget) < 22.0
                        && Point2D.distance(myX, myY, mrmTarget.x, mrmTarget.y) > 26.0);
                if (isCurrentGoal) {
                    leg1.score *= (absVNow < 4.5) ? 0.90 : 0.95;
                } else if (absVNow >= 3.0) {
                    double cAng = absoluteBearing(myX, myY, cand.x, cand.y);
                    if (Math.cos(cAng - curTravelH) < -0.30) {
                        leg1.score *= 1.12;
                    }
                }
            }
            depth1Results.add(leg1);
            lastMrmCandidates.add(new MrmPoint(cand.x, cand.y, leg1.score));
        }

        depth1Results.sort(Comparator.comparingDouble(r -> r.score));
        int expandCount = Math.min(8, depth1Results.size());

        Point2D.Double bestPt = new Point2D.Double(depth1Results.get(0).goalX, depth1Results.get(0).goalY);
        double bestTotalScore = Double.POSITIVE_INFINITY;
        List<Point2D.Double> bestFullPath = depth1Results.get(0).path;

        for (int i = 0; i < expandCount; i++) {
            MeleeLegResult leg1 = depth1Results.get(i);
            if (leg1.score >= bestTotalScore) break;

            SimState mid = leg1.endState;
            List<Point2D.Double> followUps = new ArrayList<>(10);
            followUps.add(new Point2D.Double(leg1.goalX, leg1.goalY));
            addUniqueCandidate(followUps, computeScalarCornerAntiGravPoint(mid.x, mid.y, aliveList), 20.0);
            boolean midNearWall = addRoundedWallSlidePoints(followUps, mid.x, mid.y, 150.0, 140.0, candMargin, true);
            if (midNearWall) {
                addRoundedWallSlidePoints(followUps, mid.x, mid.y, candMargin, 140.0, candMargin, false);
            } else {
                double midDirSign = (mid.velocity >= 0.0) ? 1.0 : -1.0;
                double midMoveH = mid.heading + (midDirSign < 0 ? Math.PI : 0.0);
                addUniqueCandidate(followUps, clampMeleePoint(mid.x + Math.sin(midMoveH + Math.PI * 0.5) * 150.0,
                        mid.y + Math.cos(midMoveH + Math.PI * 0.5) * 150.0, candMargin), 20.0);
                addUniqueCandidate(followUps, clampMeleePoint(mid.x + Math.sin(midMoveH - Math.PI * 0.5) * 150.0,
                        mid.y + Math.cos(midMoveH - Math.PI * 0.5) * 150.0, candMargin), 20.0);
            }

            double midStartRisk = Math.max(1e-12, computeEnhancedMeleePosRisk(
                    mid.x, mid.y, ex0, ey0, ex4, ey4, eRat, eOtherThreat, eMinOtherDist, eAggro, nEn,
                    true, maxCornerDist, crowdScale, surroundWeight, othersNow));
            double bestLeg2Score = Double.POSITIVE_INFINITY;
            MeleeLegResult bestLeg2 = null;

            for (Point2D.Double g2 : followUps) {
                MeleeLegResult leg2 = simulateMeleeLegV2(
                        mid, g2.x, g2.y, midStartRisk, aliveList,
                        ex0, ey0, ex4, ey4, eRat, eOtherThreat, eMinOtherDist, eAggro, nEn,
                        maxCornerDist, crowdScale, surroundWeight, othersNow,
                        activeWaves, ghostWaves, waveModels, totalWaveDamage, leg1.clearedMask, leg1.waveScoredDanger, false, false
                );
                if (leg2.score < bestLeg2Score) {
                    bestLeg2Score = leg2.score;
                    bestLeg2 = leg2;
                }
            }

            double combined = leg1.score + bestLeg2Score;
            if (combined < bestTotalScore) {
                bestTotalScore = combined;
                bestPt = new Point2D.Double(leg1.goalX, leg1.goalY);
                if (bestLeg2 != null) {
                    MeleeLegResult leg2Vis = simulateMeleeLegV2(
                            mid, bestLeg2.goalX, bestLeg2.goalY, midStartRisk, aliveList,
                            ex0, ey0, ex4, ey4, eRat, eOtherThreat, eMinOtherDist, eAggro, nEn,
                            maxCornerDist, crowdScale, surroundWeight, othersNow,
                            activeWaves, ghostWaves, waveModels, totalWaveDamage, leg1.clearedMask, leg1.waveScoredDanger, false, true
                    );
                    List<Point2D.Double> full = new ArrayList<>(leg1.path.size() + leg2Vis.path.size());
                    full.addAll(leg1.path);
                    full.addAll(leg2Vis.path);
                    bestFullPath = full;
                } else {
                    bestFullPath = leg1.path;
                }
            }
        }

        mrmTarget = bestPt;
        mrmLastPickTime = time;
        if (bestFullPath != null) {
            debugPathBest = bestFullPath;
        }
        executeWallSafeMeleeGoTo(myX, myY, myH, myV, mrmTarget.x, mrmTarget.y);
    }

    /** Builds the compact 6-7 rounded-corner perimeter candidate set (never pulls back into the center kill-box!). */
    private List<Point2D.Double> buildCleanMeleeCandidates(
            double px, double py, double pH, double pV, Point2D.Double prevGoal,
            double closestDist, List<EnemyState> aliveList, boolean isDepth1, long time
    ) {
        final double outerM = 20.5;
        List<Point2D.Double> out = new ArrayList<>(10);
        if (prevGoal != null) {
            out.add(clampRoundedMeleePoint(prevGoal.x, prevGoal.y, outerM));
        }
        double absV = Math.abs(pV);
        double stopDist = (absV > 0.1) ? (absV * (absV + 2.0) * 0.25) : 0.0;
        double stopAng = (pV >= 0.0) ? pH : Utils.normalAbsoluteAngle(pH + Math.PI);
        Point2D.Double stopPt = clampRoundedMeleePoint(px + Math.sin(stopAng) * stopDist,
                py + Math.cos(stopAng) * stopDist, outerM);
        if (prevGoal == null || stopPt.distance(prevGoal) > 20.0) {
            addUniqueCandidate(out, stopPt, 16.0);
        }

        // Primary perimeter wall-slides along the 150px inner box & 19.5px outer rounded-corner wall (radius = 140px)!
        boolean nearWall = addRoundedWallSlidePoints(out, px, py, 150.0, 140.0, outerM, true);
        if (nearWall) {
            if (isDepth1) {
                double randR = clamp(100.0 + Math.random() * 300.0, 100.0, Math.max(100.0, closestDist));
                double randA = Math.random() * 2.0 * Math.PI;
                addUniqueCandidate(out, clampRoundedMeleePoint(px + Math.sin(randA) * randR,
                        py + Math.cos(randA) * randR, outerM), 18.0);
            }
            addRoundedWallSlidePoints(out, px, py, outerM, 140.0, outerM, false);
        } else {
            // Deep interior (>300px from all walls): corner anti-grav + 4 local 140px offsets to reach perimeter cleanly!
            addUniqueCandidate(out, computeScalarCornerAntiGravPoint(px, py, aliveList), 18.0);
            double moveDirSign = (pV >= 0.0) ? 1.0 : -1.0;
            double baseH = pH + (moveDirSign < 0 ? Math.PI : 0.0);
            double[] offs = {0.0, Math.PI, Math.PI * 0.5, -Math.PI * 0.5};
            for (double off : offs) {
                double ang = baseH + off;
                addUniqueCandidate(out, clampRoundedMeleePoint(px + Math.sin(ang) * 140.0,
                        py + Math.cos(ang) * 140.0, outerM), 18.0);
            }
        }
        return out;
    }

    /** Clamps a Melee point inside [margin, W-margin] AND smoothly projects out of the 4 140px-radius corner dead-zones! */
    private Point2D.Double clampRoundedMeleePoint(double x, double y, double margin) {
        double cx = clamp(x, margin, bfWidth - margin);
        double cy = clamp(y, margin, bfHeight - margin);
        final double arcR = 140.0;
        double arcInX = margin + arcR;
        double arcInY = margin + arcR;
        double cornerCx = -1.0, cornerCy = -1.0;
        if (cx < arcInX && cy < arcInY) {
            cornerCx = arcInX; cornerCy = arcInY;
        } else if (cx > bfWidth - arcInX && cy < arcInY) {
            cornerCx = bfWidth - arcInX; cornerCy = arcInY;
        } else if (cx < arcInX && cy > bfHeight - arcInY) {
            cornerCx = arcInX; cornerCy = bfHeight - arcInY;
        } else if (cx > bfWidth - arcInX && cy > bfHeight - arcInY) {
            cornerCx = bfWidth - arcInX; cornerCy = bfHeight - arcInY;
        }
        if (cornerCx > 0.0) {
            double dx = cx - cornerCx;
            double dy = cy - cornerCy;
            double d = Math.hypot(dx, dy);
            if (d > arcR) {
                double s = arcR / d;
                cx = clamp(cornerCx + dx * s, margin, bfWidth - margin);
                cy = clamp(cornerCy + dy * s, margin, bfHeight - margin);
            }
        }
        return new Point2D.Double(cx, cy);
    }

    /** Circle-of-radius-140 wall-slide intersections along an inset box with exact in-box & rounded-corner arc handling. */
    private boolean addRoundedWallSlidePoints(List<Point2D.Double> out, double px, double py, double inset, double radius, double outerM, boolean filterCornerArc) {
        double cx = bfWidth * 0.5;
        double cy = bfHeight * 0.5;
        double dxC = px - cx;
        double dyC = py - cy;
        double halfW = cx - inset;
        double halfH = cy - inset;
        double distWallX = halfW - Math.abs(dxC);
        double distWallY = halfH - Math.abs(dyC);
        double rSq = radius * radius;
        List<Point2D.Double> raw = new ArrayList<>(4);

        if (distWallX < radius && distWallY < radius) {
            if (distWallX > -radius) {
                double rem = Math.sqrt(Math.max(0.0, rSq - distWallX * distWallX));
                double wx = cx + (dxC >= 0.0 ? halfW : -halfW);
                if (halfH - Math.abs(dyC + rem) > 0.0) raw.add(new Point2D.Double(wx, py + rem));
                if (halfH - Math.abs(dyC - rem) > 0.0) raw.add(new Point2D.Double(wx, py - rem));
            }
            if (distWallY > -radius) {
                double rem = Math.sqrt(Math.max(0.0, rSq - distWallY * distWallY));
                double wy = cy + (dyC >= 0.0 ? halfH : -halfH);
                if (halfW - Math.abs(dxC + rem) > 0.0) raw.add(new Point2D.Double(px + rem, wy));
                if (halfW - Math.abs(dxC - rem) > 0.0) raw.add(new Point2D.Double(px - rem, wy));
            }
        } else if (distWallX < radius && distWallX > -radius) {
            double rem = Math.sqrt(Math.max(0.0, rSq - distWallX * distWallX));
            double wx = cx + (dxC >= 0.0 ? halfW : -halfW);
            raw.add(new Point2D.Double(wx, py + rem));
            raw.add(new Point2D.Double(wx, py - rem));
        } else if (distWallY < radius && distWallY > -radius) {
            double rem = Math.sqrt(Math.max(0.0, rSq - distWallY * distWallY));
            double wy = cy + (dyC >= 0.0 ? halfH : -halfH);
            raw.add(new Point2D.Double(px + rem, wy));
            raw.add(new Point2D.Double(px - rem, wy));
        }
        if (raw.isEmpty()) return false;

        boolean addedAny = false;
        for (Point2D.Double p : raw) {
            Point2D.Double clamped = clampRoundedMeleePoint(p.x, p.y, outerM);
            if (filterCornerArc && raw.size() != 2 && clamped.distanceSq(p) > 1.0) {
                continue;
            }
            addUniqueCandidate(out, clamped, 16.0);
            addedAny = true;
        }
        return addedAny;
    }

    /** Median normalization helper: rescales finite positive values so the median equals 1.0. */
    private static void medianNormalizeArray(double[] arr) {
        int n = arr.length;
        if (n == 0) return;
        double[] sorted = Arrays.copyOf(arr, n);
        Arrays.sort(sorted);
        int lo = 0;
        while (lo < n && sorted[lo] <= 0.0) lo++;
        int hi = lo;
        while (hi < n && Double.isFinite(sorted[hi])) hi++;
        if (hi <= lo) return;
        int mid = (int) clamp((lo + hi) / 2 - 1, lo, hi - 1);
        double med = sorted[mid];
        if (med <= 1e-30 || !Double.isFinite(med)) return;
        double scale = 1.0 / med;
        for (int i = 0; i < n; i++) {
            if (Double.isFinite(arr[i])) arr[i] *= scale;
        }
    }

    /** Exact Robocode velocity update for Cosine-Turn GoTo (100% sim-to-real parity, ZERO wall hits!). */
    private static double robocodeNewVelForDist(double vel, double dist) {
        double decelTime = Math.max(1.0, Math.ceil(Math.sqrt(Math.max(0.0, dist) + 1.0) - 0.5));
        double decelDist = decelTime * (decelTime - 1.0);
        double goalVel = Math.min(8.0, (decelTime - 1.0) * 2.0 + (dist - decelDist) / decelTime);
        if (vel >= 0.0) {
            return clamp(goalVel, vel - 2.0, vel + 1.0);
        }
        double maxDec = clamp(-vel * 0.5 + 1.0, 1.0, 2.0);
        return clamp(goalVel, vel - 1.0, vel + maxDec);
    }

    /** Simulates exact Cosine-Turn GoTo trajectory up to arrival or 90 ticks (aborts immediately on wall breach!). */
    private List<Point2D.Double> simulateMeleeCosinePath(double startX, double startY, double startH, double startV, double goalX, double goalY) {
        List<Point2D.Double> path = new ArrayList<>(48);
        double x = startX, y = startY, h = startH, v = startV;
        double distRem = Point2D.distance(x, y, goalX, goalY);
        double sinH = Math.sin(h), cosH = Math.cos(h);
        boolean inline = false;
        double bearing = absoluteBearing(x, y, goalX, goalY);
        for (int step = 0; step < 90; step++) {
            if (!inline && (distRem > 1.0 || Math.abs(v) > 0.1)) {
                double maxTurn = Math.toRadians(10.0 - 0.75 * Math.abs(v));
                bearing = absoluteBearing(x, y, goalX, goalY);
                double off = Utils.normalRelativeAngle(bearing - h);
                if (Math.abs(off) > Math.PI * 0.5) {
                    off = Utils.normalRelativeAngle(off + Math.PI);
                    v = -v;
                    h = Utils.normalAbsoluteAngle(h + Math.PI);
                }
                off = clamp(off, -maxTurn, maxTurn);
                h = Utils.normalAbsoluteAngle(h + off);
                sinH = Math.sin(h);
                cosH = Math.cos(h);
                if (Math.abs(off) < 1e-4) inline = true;
            }
            double dScale = Math.abs(Math.cos(Utils.normalRelativeAngle(bearing - h))) * Math.min(20.0, distRem);
            v = robocodeNewVelForDist(v, dScale);
            x += sinH * v;
            y += cosH * v;
            path.add(new Point2D.Double(x, y));
            if (!fieldRect.contains(x, y)) {
                break;
            }
            if (v > distRem) inline = false;
            distRem = inline ? Math.abs(distRem - v) : Point2D.distance(x, y, goalX, goalY);
            if (Math.abs(distRem) <= 0.1 && Math.abs(v) <= 0.1) break;
        }
        return path;
    }

    /** Executes Cosine-Turn GoTo with exact planned-motion sync for predictNextSelfPos(). */
    private void executeMeleeCosineGoTo(double myX, double myY, double myH, double goalX, double goalY) {
        double dist = Point2D.distance(myX, myY, goalX, goalY);
        double dir = 1.0;
        double ang = (dist < 1.0) ? 0.0 : Utils.normalRelativeAngle(absoluteBearing(myX, myY, goalX, goalY) - myH);
        if (Math.abs(ang) > Math.PI * 0.5) {
            dir = -1.0;
            ang = (ang > 0.0) ? (ang - Math.PI) : (ang + Math.PI);
        }
        double aheadDist = Math.abs(Math.cos(ang)) * Math.min(20.0, dist);
        plannedTurnRad = ang;
        plannedMaxVel = Math.min(8.0, aheadDist);
        plannedMoveDir = (aheadDist <= 0.01) ? 0.0 : dir;
        setTurnRightRadians(ang);
        setMaxVelocity(8.0);
        setAhead(aheadDist * dir);
    }

    /** 2-Depth Wave-Driven Leg Simulator with Depth-2 Simultaneous Ghost Waves & Smooth 1/d^2.5 Spacing. */
    private MeleeLegResult simulateMeleeLegV2(
            SimState start, double goalX, double goalY, double startPosRisk, List<EnemyState> aliveList,
            double[] ex0, double[] ey0, double[] ex4, double[] ey4, double[] eRat,
            double[] eOtherThreat, double[] eMinOtherDist, double[] eAggro, int nEn,
            double maxCornerDist, double crowdScale, double surroundWeight, int othersNow,
            List<EnemyWave> activeWaves, List<EnemyWave> ghostWaves, EnemyModel[] waveModels, double totalWaveDamage,
            int alreadyClearedMask, double[] prevWaveDanger, boolean stopOnFirstWaveBreak, boolean recordPath
    ) {
        SimState cur = start.copy();
        List<Point2D.Double> path = recordPath ? new ArrayList<>(48) : null;
        if (recordPath) path.add(new Point2D.Double(cur.x, cur.y));

        double posRiskSum = 0.0;
        double waveDangerSum = 0.0;
        double speedSum = 0.0;
        int numWaves = activeWaves.size();
        int clearedMask = alreadyClearedMask;
        int allMask = (numWaves > 0) ? ((1 << numWaves) - 1) : 0;
        boolean[] waveHitLogged = (numWaves > 0) ? new boolean[numWaves] : null;
        double[] waveMaxDanger = (numWaves > 0) ? new double[numWaves] : null;

        final int maxTicks = 120;
        int actualTicks = 0;
        boolean brokeAnyWaveThisLeg = false;

        int numGhosts = (ghostWaves != null) ? ghostWaves.size() : 0;
        int ghostClearedMask = 0;
        double ghostDangerSum = 0.0;

        for (int step = 1; step <= maxTicks; step++) {
            stepWallSafeMeleeGoTo(cur, goalX, goalY);
            if (recordPath) path.add(new Point2D.Double(cur.x, cur.y));
            actualTicks = step;
            speedSum += Math.abs(cur.velocity);

            posRiskSum += computeEnhancedMeleePosRisk(
                    cur.x, cur.y, ex0, ey0, ex4, ey4, eRat, eOtherThreat, eMinOtherDist, eAggro, nEn,
                    true, maxCornerDist, crowdScale, surroundWeight, othersNow);

            // Exact single-tick crossing evaluation (ticksToHit <= 1.0) to avoid multi-tick shell bias against moving paths
            // Eliminates the 108px multi-tick max-shell bias that penalized moving bots and killed AvgV!
            for (int wi = 0; wi < numWaves; wi++) {
                if ((clearedMask & (1 << wi)) != 0) continue;
                EnemyWave w = activeWaves.get(wi);
                double currR = (cur.time - w.fireTime) * w.bulletSpeed;
                double d = Point2D.distance(w.fireX, w.fireY, cur.x, cur.y);
                if (currR + w.bulletSpeed >= d) {
                    waveMaxDanger[wi] = evaluateMeleeWaveThreatAtPoint(w, waveModels[wi], cur.x, cur.y, d, ex0, ey0, nEn, aliveList);
                    waveHitLogged[wi] = true;
                    clearedMask |= (1 << wi);
                    brokeAnyWaveThisLeg = true;
                }
            }

            // Simultaneous Ghost Waves evaluated on Depth 2 only (prevents Depth-1 reversal flicker)
            if (!stopOnFirstWaveBreak && numGhosts > 0) {
                for (int gi = 0; gi < numGhosts; gi++) {
                    if ((ghostClearedMask & (1 << gi)) != 0) continue;
                    EnemyWave gw = ghostWaves.get(gi);
                    double currR = (cur.time - gw.fireTime) * gw.bulletSpeed;
                    if (currR < 0.0) continue;
                    double d = Point2D.distance(gw.fireX, gw.fireY, cur.x, cur.y);
                    if (currR + gw.bulletSpeed >= d) {
                        double angNow = absoluteBearing(gw.fireX, gw.fireY, cur.x, cur.y);
                        double angHW = Math.atan(30.0 / Math.max(30.0, d));
                        double dHO = Utils.normalRelativeAngle(angNow - gw.meleeAngHO) / Math.max(0.01, angHW);
                        double dLin = Utils.normalRelativeAngle(angNow - gw.meleeAngLin) / Math.max(0.01, angHW);
                        double cauchy = 0.50 / (1.0 + 0.656532328 * dHO * dHO)
                                + 0.50 / (1.0 + 0.656532328 * dLin * dLin);
                        ghostDangerSum += 0.25 * gw.bulletDamage * cauchy;
                        ghostClearedMask |= (1 << gi);
                    }
                }
            }

            boolean arrivedAtGoal = Point2D.distanceSq(cur.x, cur.y, goalX, goalY) <= 9.0 && Math.abs(cur.velocity) <= 0.5;
            if (stopOnFirstWaveBreak && brokeAnyWaveThisLeg && step >= 6) {
                break;
            }
            if (numWaves > 0 && clearedMask == allMask && arrivedAtGoal && step >= 8) {
                break;
            }
            if (numWaves == 0 && step >= 22) {
                break;
            }
        }

        if (numWaves > 0) {
            for (int wi = 0; wi < numWaves; wi++) {
                if ((alreadyClearedMask & (1 << wi)) != 0) continue;
                double alreadyScored = (prevWaveDanger != null && wi < prevWaveDanger.length) ? prevWaveDanger[wi] : 0.0;
                if (waveHitLogged[wi]) {
                    waveDangerSum += Math.max(0.0, waveMaxDanger[wi] - alreadyScored);
                } else if (!stopOnFirstWaveBreak && alreadyScored <= 0.0) {
                    EnemyWave w = activeWaves.get(wi);
                    double d = Point2D.distance(w.fireX, w.fireY, cur.x, cur.y);
                    double td = evaluateMeleeWaveThreatAtPoint(w, waveModels[wi], cur.x, cur.y, d, ex0, ey0, nEn, aliveList);
                    waveDangerSum += 0.45 * td;
                }
            }
        }
        waveDangerSum += ghostDangerSum;

        double avgPosRisk = posRiskSum / Math.max(1, actualTicks);
        double posRatio = avgPosRisk / startPosRisk;
        // Penalize driving toward the closest threat within 470px (keeps ClstD high & slashes <400px damage!)
        if (nEn > 0) {
            double legDist = Point2D.distance(start.x, start.y, cur.x, cur.y);
            if (legDist > 12.0) {
                double legAng = absoluteBearing(start.x, start.y, cur.x, cur.y);
                int cIdx = 0;
                double cDSq = Double.POSITIVE_INFINITY;
                for (int i = 0; i < nEn; i++) {
                    double dSq = Point2D.distanceSq(start.x, start.y, ex0[i], ey0[i]);
                    if (dSq < cDSq) { cDSq = dSq; cIdx = i; }
                }
                if (cDSq < 220000.0) {
                    double bearC = absoluteBearing(start.x, start.y, ex0[cIdx], ey0[cIdx]);
                    double towardC = Math.max(0.0, Math.cos(legAng - bearC));
                    posRatio *= (1.0 + 0.14 * towardC);
                }
            }
        }
        double avgSpeed = speedSum / Math.max(1, actualTicks);
        double speedMult = 1.0 + 0.04 * clamp((6.2 - avgSpeed) / 6.2, 0.0, 1.0);
        double waveTerm = (totalWaveDamage > 0.01) ? (20.0 / totalWaveDamage) * waveDangerSum : 0.0;
        double totalScore = (waveTerm + posRatio) * (1.0 + posRatio) * speedMult;
        return new MeleeLegResult(goalX, goalY, totalScore, cur, clearedMask, waveMaxDanger, path);
    }

    /** Smooth High-Spacing 1/d^2.5 Positional Risk + botsCloser + Open-Corner & Continuous 3-Bot Triangle Control. */
    private double computeEnhancedMeleePosRisk(
            double px, double py, double[] ex0, double[] ey0, double[] ex4, double[] ey4,
            double[] eRat, double[] eOtherThreat, double[] eMinOtherDist, double[] eAggro, int nEn,
            boolean checkProjCollision, double maxCornerDist, double crowdScale, double surroundWeight, int othersNow
    ) {
        double risk = 0.0;
        double dirSumX = 0.0, dirSumY = 0.0, dirSumW = 0.0;
        double minEnemyDistSq = Double.POSITIVE_INFINITY;

        for (int i = 0; i < nEn; i++) {
            double dx = ex0[i] - px;
            double dy = ey0[i] - py;
            double dSqNow = dx * dx + dy * dy;
            double dSq = dSqNow;
            if (checkProjCollision) {
                double dx4 = ex4[i] - px;
                double dy4 = ey4[i] - py;
                double dSqP = dx4 * dx4 + dy4 * dy4;
                if (dSqP < dSq) dSq = dSqP;
            }

            double dSafe = Math.max(40.0, Math.sqrt(dSq));
            double aggroMult = 1.0 + 0.25 * (eAggro[i] - 1.0);
            if (othersNow >= 2) {
                int botsCloser = 0;
                double threshSq = dSqNow * 0.85;
                for (int j = 0; j < nEn; j++) {
                    if (i == j) continue;
                    double oSq = (ex0[i] - ex0[j]) * (ex0[i] - ex0[j]) + (ey0[i] - ey0[j]) * (ey0[i] - ey0[j]);
                    if (oSq < threshSq) botsCloser++;
                }
                if (dSafe >= 380.0) {
                    aggroMult /= (1.0 + 0.22 * Math.min(3, botsCloser));
                }
                if (botsCloser == 0 && dSafe < 430.0) {
                    aggroMult *= (othersNow == 2) ? 1.55 : 1.18;
                } else if (othersNow == 2 && botsCloser == 0) {
                    aggroMult *= 1.55;
                }
            }
            // Smooth 1/d^2.5 spacing: strong crowd ejection while staying cleanly balanced with waveTerm!
            double dPow = dSq * Math.sqrt(dSafe);
            double r = (eRat[i] * aggroMult) / Math.max(400.0, dPow);
            if (dSq < 2704.0) r += 100.0;
            if (dSq < 1369.0) r += 100000.0;
            risk += r;

            if (dSqNow < minEnemyDistSq) minEnemyDistSq = dSqNow;
            double d = Math.max(40.0, Math.sqrt(dSqNow));
            double invD = 1.0 / d;
            double invD2 = invD * invD;
            dirSumX += dx * invD2;
            dirSumY += dy * invD2;
            dirSumW += invD;
        }

        double surroundFactor = (dirSumW > 1e-9) ? clamp(1.0 - Math.hypot(dirSumX, dirSumY) / dirSumW, 0.0, 1.0) : 0.0;
        double surroundMult = 1.0 + surroundWeight * surroundFactor * surroundFactor;

        double minEnemyDist = Math.sqrt(minEnemyDistSq);
        // Smooth continuous 3-Bot Triangle gradient: strictly rewards moving farther from {A, B} than d(A, B)!
        double triMult = 1.0;
        if (othersNow == 2 && nEn == 2) {
            double dAB = Point2D.distance(ex0[0], ey0[0], ex0[1], ey0[1]);
            double dMe0 = Point2D.distance(px, py, ex0[0], ey0[0]);
            double dMe1 = Point2D.distance(px, py, ex0[1], ey0[1]);
            double minDMe = Math.max(80.0, Math.min(dMe0, dMe1));
            double triRat = clamp(dAB / minDMe, 0.2, 2.5);
            triMult = 1.0 + 0.85 * triRat * triRat;
        }
        double dxCorner = Math.min(px, bfWidth - px);
        double dyCorner = Math.min(py, bfHeight - py);
        double cornerNorm = clamp(Math.hypot(dxCorner, dyCorner) / Math.max(1.0, maxCornerDist), 0.0, 1.0);
        // Open-corner preference across all phases + smooth Perimeter Evacuation outside 135px!
        double openCornerFactor = clamp((minEnemyDist - 220.0) / 180.0, 0.0, 1.0);
        double cornerMult = 1.0 - (0.14 * openCornerFactor * (1.0 - cornerNorm));
        double edgeDist = Math.min(dxCorner, dyCorner);
        double centerNorm = clamp((edgeDist - 135.0) / 265.0, 0.0, 1.0);
        double openCenterMult = 1.0 + 0.34 * Math.pow(centerNorm, 1.3);
        return risk * triMult * cornerMult * surroundMult * openCenterMult;
    }

    /** Evaluates true expected damage (bulletDmg * pHit) of one Melee EnemyWave at simulated point (px, py). */
    private double evaluateMeleeWaveThreatAtPoint(
            EnemyWave w, EnemyModel wm, double px, double py, double d,
            double[] ex0, double[] ey0, int nEn, List<EnemyState> aliveList
    ) {
        double angNow = absoluteBearing(w.fireX, w.fireY, px, py);
        double angHW = Math.atan(26.0 / Math.max(30.0, d));

        // 1) Direct-target hit probability: 3 analytical lines (HO/Lin/Circ) + 47-bin Cauchy GF + DC!
        double hitProb;
        if (wm != null) {
            hitProb = wm.evaluateMeleeWavePointDanger(w, angNow, d, computeGuessFactor(w, px, py));
        } else {
            double dHO = Utils.normalRelativeAngle(angNow - w.meleeAngHO) / Math.max(0.01, angHW);
            double dLin = Utils.normalRelativeAngle(angNow - w.meleeAngLin) / Math.max(0.01, angHW);
            hitProb = 0.50 / (1.0 + dHO * dHO) + 0.50 / (1.0 + dLin * dLin);
        }

        // 2) Stray-bullet danger aimed at OTHER enemies (capped cleanly so it never overwhelms positional risk!)
        double strayProb = 0.0;
        for (int oi = 0; oi < w.otherTargetCount; oi++) {
            double dO = Utils.normalRelativeAngle(angNow - w.otherTargetAngles[oi]) / Math.max(0.01, angHW);
            if (Math.abs(dO) < 4.0) {
                double cO = 1.0 / (1.0 + 0.6565 * dO * dO);
                double pastAtten = (d > w.otherTargetDists[oi] + 60.0) ? 0.45 : 1.0;
                double contrib = w.otherTargetWeights[oi] * cO * pastAtten;
                if (contrib > strayProb) strayProb = contrib;
            }
        }

        // 3) Active Bullet Shadows + Dynamic Bot-Body Human-Shield Shadows + Static Occlusion!
        double occMult = w.getShadowMult(angNow);
        if (occMult > 0.15 && !w.shadows.isEmpty()) {
            double gfNow = computeGuessFactor(w, px, py);
            for (int si = 0; si < w.shadows.size(); si++) {
                double[] sh = w.shadows.get(si);
                if (gfNow >= sh[0] && gfNow <= sh[1]) {
                    occMult = Math.min(occMult, 0.10);
                    break;
                }
            }
        }
        if (occMult > 0.20) {
            for (int ei = 0; ei < nEn; ei++) {
                if (aliveList.get(ei).name.equals(w.ownerName)) continue;
                double dB = Point2D.distance(w.fireX, w.fireY, ex0[ei], ey0[ei]);
                if (dB > 25.0 && dB < d - 24.0) {
                    double bAng = absoluteBearing(w.fireX, w.fireY, ex0[ei], ey0[ei]);
                    if (Math.abs(Utils.normalRelativeAngle(angNow - bAng)) < Math.atan(16.0 / dB)) {
                        occMult = Math.min(occMult, 0.18);
                        break;
                    }
                }
            }
        }

        double gapAtten = (w.scanGap > 10.0) ? 0.85 : 1.0;
        return w.bulletDamage * gapAtten * (w.meleeTargetLikelihood * hitProb + 0.38 * strayProb) * occMult;
    }

    /** Wall-safe GoTo steering using pre+post-turn wall-ray clearance for full-speed 24px wall-gliding without collisions. */
    private void executeWallSafeMeleeGoTo(double myX, double myY, double myH, double myV, double goalX, double goalY) {
        double distToGoal = Point2D.distance(myX, myY, goalX, goalY);
        if (distToGoal <= 2.0) {
            plannedTurnRad = 0.0;
            plannedMaxVel = 0.0;
            plannedMoveDir = 0.0;
            setTurnRightRadians(0.0);
            setMaxVelocity(0.0);
            setAhead(0.0);
            return;
        }
        double angToGoal = absoluteBearing(myX, myY, goalX, goalY);
        double turn = Utils.normalRelativeAngle(angToGoal - myH);
        double dir = 1.0;
        double moveH = myH;
        if (Math.abs(turn) > Math.PI * 0.5) {
            moveH = Utils.normalAbsoluteAngle(myH + Math.PI);
            turn = Utils.normalRelativeAngle(angToGoal - moveH);
            dir = -1.0;
        }

        // If decelerating through zero near a wall, check BOTH pre-turn & post-turn reverse wall clearance!
        if (dir * myV < 0.0 && Math.abs(myV) > 0.5) {
            double maxTurn = Math.toRadians(10.0 - 0.75 * Math.abs(myV));
            double nextMoveH = Utils.normalAbsoluteAngle(moveH + clamp(turn, -maxTurn, maxTurn));
            double revRayPre = rayDistToWall(myX, myY, Utils.normalAbsoluteAngle(moveH + Math.PI));
            double revRayPost = rayDistToWall(myX, myY, Utils.normalAbsoluteAngle(nextMoveH + Math.PI));
            double brakeWallDist = Math.max(0.0, Math.min(revRayPre, revRayPost) - 0.50);
            double absV = Math.abs(myV);
            int decelTicks = (int) Math.floor(absV / 2.0);
            double brakeDist = Math.max(0.0, (absV - 1.0 - decelTicks) * decelTicks) + Math.min(2.0, absV);
            if (brakeDist > brakeWallDist) {
                turn = 0.0;
            }
            plannedTurnRad = turn;
            plannedMaxVel = 8.0;
            plannedMoveDir = dir;
            setTurnRightRadians(turn);
            setMaxVelocity(8.0);
            setAhead(100.0 * dir);
            return;
        }

        // Zero-Wall-Slam Deflection Guard: never rotate into a wall closer than our minimum braking distance!
        double absVNow = Math.abs(myV);
        double maxTurnNow = Math.toRadians(10.0 - 0.75 * absVNow);
        double clampedTurn = clamp(turn, -maxTurnNow, maxTurnNow);
        double nextMoveHNow = Utils.normalAbsoluteAngle(moveH + clampedTurn);
        double rayNext = rayDistToWall(myX, myY, nextMoveHNow);
        int kDecNow = (int) Math.floor(absVNow / 2.0);
        double minBrakeNow = Math.max(0.0, (absVNow - 1.0 - kDecNow) * kDecNow) + Math.max(0.0, absVNow - 2.0) + 1.5;
        if (absVNow > 1.5 && rayNext < minBrakeNow) {
            double ray0 = rayDistToWall(myX, myY, moveH);
            double rayP = rayDistToWall(myX, myY, Utils.normalAbsoluteAngle(moveH + maxTurnNow));
            double rayM = rayDistToWall(myX, myY, Utils.normalAbsoluteAngle(moveH - maxTurnNow));
            if (rayP >= rayM && rayP >= ray0) {
                turn = maxTurnNow;
                nextMoveHNow = Utils.normalAbsoluteAngle(moveH + maxTurnNow);
                rayNext = rayP;
            } else if (rayM >= ray0) {
                turn = -maxTurnNow;
                nextMoveHNow = Utils.normalAbsoluteAngle(moveH - maxTurnNow);
                rayNext = rayM;
            } else {
                turn = 0.0;
                nextMoveHNow = moveH;
                rayNext = ray0;
            }
        }
        double wallDist = Math.max(0.0, Math.min(rayDistToWall(myX, myY, moveH), rayNext) - 0.35);
        double effDist = Math.min(distToGoal, wallDist);
        double maxSpeed = 8.0;
        if (effDist <= 0.0 || (absVNow > 1.5 && rayNext < minBrakeNow - 0.5)) {
            maxSpeed = 0.0;
        } else if (effDist < 20.0) {
            int n = (int) ((Math.sqrt(4.0 * effDist + 1.0) - 1.0) * 0.5);
            maxSpeed = Math.min(8.0, n + effDist / (n + 1.0));
        }
        plannedTurnRad = turn;
        plannedMaxVel = maxSpeed;
        plannedMoveDir = (maxSpeed <= 0.01) ? 0.0 : dir;
        setTurnRightRadians(turn);
        setMaxVelocity(maxSpeed);
        setAhead(100.0 * dir);
    }

    /** Exact simulator counterpart of executeWallSafeMeleeGoTo (100% sim-to-real parity!). */
    private void stepWallSafeMeleeGoTo(SimState cur, double goalX, double goalY) {
        double distToGoal = Point2D.distance(cur.x, cur.y, goalX, goalY);
        if (distToGoal <= 2.0) {
            stepPhysics(cur, cur.heading, 0.0);
            return;
        }
        double angToGoal = absoluteBearing(cur.x, cur.y, goalX, goalY);
        double turn = Utils.normalRelativeAngle(angToGoal - cur.heading);
        double dir = 1.0;
        double moveH = cur.heading;
        if (Math.abs(turn) > Math.PI * 0.5) {
            moveH = Utils.normalAbsoluteAngle(cur.heading + Math.PI);
            turn = Utils.normalRelativeAngle(angToGoal - moveH);
            dir = -1.0;
        }
        if (dir * cur.velocity < 0.0 && Math.abs(cur.velocity) > 0.5) {
            double maxTurn = Math.toRadians(10.0 - 0.75 * Math.abs(cur.velocity));
            double nextMoveH = Utils.normalAbsoluteAngle(moveH + clamp(turn, -maxTurn, maxTurn));
            double revRayPre = rayDistToWall(cur.x, cur.y, Utils.normalAbsoluteAngle(moveH + Math.PI));
            double revRayPost = rayDistToWall(cur.x, cur.y, Utils.normalAbsoluteAngle(nextMoveH + Math.PI));
            double brakeWallDist = Math.max(0.0, Math.min(revRayPre, revRayPost) - 0.50);
            double absV = Math.abs(cur.velocity);
            int decelTicks = (int) Math.floor(absV / 2.0);
            double brakeDist = Math.max(0.0, (absV - 1.0 - decelTicks) * decelTicks) + Math.min(2.0, absV);
            double desiredAng = (brakeDist > brakeWallDist) ? moveH : angToGoal;
            stepPhysics(cur, desiredAng, 8.0);
            return;
        }
        double absVSim = Math.abs(cur.velocity);
        double maxTurnSim = Math.toRadians(10.0 - 0.75 * absVSim);
        double nextMoveHSim = Utils.normalAbsoluteAngle(moveH + clamp(turn, -maxTurnSim, maxTurnSim));
        double rayNextSim = rayDistToWall(cur.x, cur.y, nextMoveHSim);
        int kDecSim = (int) Math.floor(absVSim / 2.0);
        double minBrakeSim = Math.max(0.0, (absVSim - 1.0 - kDecSim) * kDecSim) + Math.max(0.0, absVSim - 2.0) + 1.5;
        double simAng = angToGoal;
        if (absVSim > 1.5 && rayNextSim < minBrakeSim) {
            double ray0 = rayDistToWall(cur.x, cur.y, moveH);
            double rayP = rayDistToWall(cur.x, cur.y, Utils.normalAbsoluteAngle(moveH + maxTurnSim));
            double rayM = rayDistToWall(cur.x, cur.y, Utils.normalAbsoluteAngle(moveH - maxTurnSim));
            if (rayP >= rayM && rayP >= ray0) {
                nextMoveHSim = Utils.normalAbsoluteAngle(moveH + maxTurnSim);
                simAng = nextMoveHSim;
                rayNextSim = rayP;
            } else if (rayM >= ray0) {
                nextMoveHSim = Utils.normalAbsoluteAngle(moveH - maxTurnSim);
                simAng = nextMoveHSim;
                rayNextSim = rayM;
            } else {
                nextMoveHSim = moveH;
                simAng = moveH;
                rayNextSim = ray0;
            }
        }
        double wallDist = Math.max(0.0, Math.min(rayDistToWall(cur.x, cur.y, moveH), rayNextSim) - 0.35);
        double effDist = Math.min(distToGoal, wallDist);
        double maxSpeed = 8.0;
        if (effDist <= 0.0 || (absVSim > 1.5 && rayNextSim < minBrakeSim - 0.5)) {
            maxSpeed = 0.0;
        } else if (effDist < 20.0) {
            int n = (int) ((Math.sqrt(4.0 * effDist + 1.0) - 1.0) * 0.5);
            maxSpeed = Math.min(8.0, n + effDist / (n + 1.0));
        }
        stepPhysics(cur, simAng, maxSpeed);
    }

    /** Corner-attracting + enemy-repelling anti-gravity candidate generator. */
    private Point2D.Double computeScalarCornerAntiGravPoint(double myX, double myY, List<EnemyState> aliveList) {
        double[][] corners = {
                {55.0, 55.0}, {bfWidth - 55.0, 55.0},
                {55.0, bfHeight - 55.0}, {bfWidth - 55.0, bfHeight - 55.0}
        };
        // Pick the best corner combining proximity and openness (low enemy presence!)
        double bestCornerX = corners[0][0], bestCornerY = corners[0][1];
        double bestCornerScore = Double.POSITIVE_INFINITY;
        for (double[] c : corners) {
            double dMe = Point2D.distance(myX, myY, c[0], c[1]);
            double enemyCrowd = 0.0;
            for (EnemyState e : aliveList) {
                double de = Point2D.distance(e.x, e.y, c[0], c[1]);
                enemyCrowd += 45000.0 / Math.max(2500.0, de * de);
            }
            double sc = dMe * (1.0 + enemyCrowd);
            if (sc < bestCornerScore) {
                bestCornerScore = sc;
                bestCornerX = c[0];
                bestCornerY = c[1];
            }
        }

        double fx = 0.0, fy = 0.0;
        // Pull toward best open corner: 0.5 / (500 + dist)
        double cDist = Point2D.distance(myX, myY, bestCornerX, bestCornerY);
        double cAng = absoluteBearing(myX, myY, bestCornerX, bestCornerY);
        double cForce = 0.75 / (420.0 + cDist);
        fx += Math.sin(cAng) * cForce;
        fy += Math.cos(cAng) * cForce;

        // Push away from every enemy: -1 / dist
        for (EnemyState e : aliveList) {
            double d = Math.max(40.0, Point2D.distance(myX, myY, e.x, e.y));
            double ang = absoluteBearing(myX, myY, e.x, e.y);
            double f = 1.0 / d;
            fx -= Math.sin(ang) * f;
            fy -= Math.cos(ang) * f;
        }

        double mag = Math.hypot(fx, fy);
        if (mag < 1e-9) {
            return clampMeleePoint(bestCornerX, bestCornerY, 24.0);
        }
        double step = 165.0;
        return clampMeleePoint(myX + (fx / mag) * step, myY + (fy / mag) * step, 24.0);
    }

    private Point2D.Double clampMeleePoint(double x, double y, double margin) {
        return new Point2D.Double(clamp(x, margin, bfWidth - margin), clamp(y, margin, bfHeight - margin));
    }

    private static void addUniqueCandidate(List<Point2D.Double> out, Point2D.Double pt, double minSep) {
        double minSepSq = minSep * minSep;
        for (Point2D.Double existing : out) {
            if (existing.distanceSq(pt) < minSepSq) return;
        }
        out.add(pt);
    }

    /** Adds wall-sliding candidate points so corner surfing glides smoothly along adjacent walls. */
    private void addCornerWallSlideCandidates(List<Point2D.Double> out, double myX, double myY, double step) {
        double nearWallX = (myX < bfWidth * 0.5) ? 26.0 : (bfWidth - 26.0);
        double nearWallY = (myY < bfHeight * 0.5) ? 26.0 : (bfHeight - 26.0);
        if (Math.abs(myX - nearWallX) < 165.0) {
            addUniqueCandidate(out, clampMeleePoint(nearWallX, myY + step, 26.0), 20.0);
            addUniqueCandidate(out, clampMeleePoint(nearWallX, myY - step, 26.0), 20.0);
        }
        if (Math.abs(myY - nearWallY) < 165.0) {
            addUniqueCandidate(out, clampMeleePoint(myX + step, nearWallY, 26.0), 20.0);
            addUniqueCandidate(out, clampMeleePoint(myX - step, nearWallY, 26.0), 20.0);
        }
    }

    /** Computes circle-of-radius-R wall-slide intersections along an inset box at `inset` px from the battlefield walls. */
    private boolean addScalarCircleWallPoints(List<Point2D.Double> out, double px, double py, double inset, double radius) {
        double cx = bfWidth * 0.5;
        double cy = bfHeight * 0.5;
        double dxC = px - cx;
        double dyC = py - cy;
        double halfW = cx - inset;
        double halfH = cy - inset;
        double distWallX = halfW - Math.abs(dxC);
        double distWallY = halfH - Math.abs(dyC);
        boolean added = false;
        double rSq = radius * radius;
        double clampM = Math.min(20.0, inset);
        if (distWallX < radius) {
            double rem = Math.sqrt(Math.max(0.0, rSq - distWallX * distWallX));
            double wx = cx + (dxC >= 0.0 ? halfW : -halfW);
            addUniqueCandidate(out, clampMeleePoint(wx, py + rem, clampM), 20.0);
            addUniqueCandidate(out, clampMeleePoint(wx, py - rem, clampM), 20.0);
            added = true;
        }
        if (distWallY < radius) {
            double rem = Math.sqrt(Math.max(0.0, rSq - distWallY * distWallY));
            double wy = cy + (dyC >= 0.0 ? halfH : -halfH);
            addUniqueCandidate(out, clampMeleePoint(px + rem, wy, clampM), 20.0);
            addUniqueCandidate(out, clampMeleePoint(px - rem, wy, clampM), 20.0);
            added = true;
        }
        return added;
    }

    /** Legacy 2-depth wave-driven Melee surfing leg simulator (kept for reference). */
    private MeleeLegResult simulateMeleeLeg(
            SimState start, double goalX, double goalY, double startPosRisk, List<EnemyState> aliveList,
            double[] ex0, double[] ey0, double[] ex4, double[] ey4, double[] eRat, int nEn,
            double maxCornerDist, double crowdScale, double surroundWeight,
            List<EnemyWave> activeWaves, double totalWaveDamage,
            int alreadyClearedMask, double[] prevWaveDanger, boolean stopOnFirstWaveBreak, boolean recordPath
    ) {
        SimState cur = start.copy();
        List<Point2D.Double> path = recordPath ? new ArrayList<>(48) : null;
        if (recordPath) path.add(new Point2D.Double(cur.x, cur.y));

        double posRiskSum = 0.0;
        double waveDangerSum = 0.0;
        int numWaves = activeWaves.size();
        int clearedMask = alreadyClearedMask;
        int allMask = (numWaves > 0) ? ((1 << numWaves) - 1) : 0;
        boolean[] waveHitLogged = (numWaves > 0) ? new boolean[numWaves] : null;
        double[] waveMaxDanger = (numWaves > 0) ? new double[numWaves] : null;

        // Full wave-driven horizon (up to 120 ticks so long-range 3.0 sniper bullets are surfed all the way to break!)
        final int maxTicks = 120;
        int actualTicks = 0;
        boolean brokeAnyWaveThisLeg = false;

        for (int step = 1; step <= maxTicks; step++) {
            stepWallSafeMeleeGoTo(cur, goalX, goalY);
            if (recordPath) path.add(new Point2D.Double(cur.x, cur.y));
            actualTicks = step;

            posRiskSum += computeScalarMeleePosRiskFast(
                    cur.x, cur.y, ex0, ey0, ex4, ey4, eRat, nEn, true, maxCornerDist, crowdScale, surroundWeight);

            // Evaluate exact intersection against all NOT-YET-CLEARED incoming melee waves!
            for (int wi = 0; wi < numWaves; wi++) {
                if ((clearedMask & (1 << wi)) != 0) continue;
                EnemyWave w = activeWaves.get(wi);
                double prevR = (cur.time - 1 - w.fireTime) * w.bulletSpeed;
                double currR = (cur.time - w.fireTime) * w.bulletSpeed;
                double d = Point2D.distance(w.fireX, w.fireY, cur.x, cur.y);

                if (currR >= d - 25.5 && prevR <= d + 25.5) {
                    double gf = computeGuessFactor(w, cur.x, cur.y);
                    double angNow = absoluteBearing(w.fireX, w.fireY, cur.x, cur.y);
                    double angHW = Math.atan(30.0 / Math.max(30.0, d));

                    // Peak-normalized wave danger (direct hit ≈ 1.0, balanced with 20 / totalWaveDamage scaling)
                    double halfW = Math.atan(24.0 / Math.max(28.0, d)) / Math.max(0.05, w.maxEscapeAngle);
                    double peakRef = Math.max(0.14, w.maxDangerBin * 2.4);
                    double wd = Math.min(1.40, integrateWaveDanger(w, clamp(gf - halfW, -1.0, 1.0), clamp(gf + halfW, -1.0, 1.0)) / peakRef);
                    double dHO = Utils.normalRelativeAngle(angNow - w.directAngle) / Math.max(0.01, angHW);
                    double cauchyHO = 1.0 / (1.0 + 0.656532328 * dHO * dHO);
                    wd += 0.42 * (w.dangerBins[MID_BIN] / Math.max(1e-6, w.maxDangerBin)) * cauchyHO;

                    // Multi-target stray-bullet danger (avoid walking into firing lanes aimed at OTHER bots!)
                    double strayDanger = 0.0;
                    for (int oi = 0; oi < w.otherTargetCount; oi++) {
                        double dO = Utils.normalRelativeAngle(angNow - w.otherTargetAngles[oi]) / Math.max(0.01, angHW);
                        if (Math.abs(dO) < 4.5) {
                            double cO = 1.0 / (1.0 + 0.656532328 * dO * dO);
                            double pastAtten = (d > w.otherTargetDists[oi] + 60.0) ? 0.55 : 1.0;
                            double contrib = w.otherTargetWeights[oi] * cO * pastAtten;
                            if (contrib > strayDanger) strayDanger = contrib;
                        }
                    }

                    // Robot-body occlusion: if another living bot sits strictly between shooter and us, it absorbs the shot!
                    double occlusionMult = 1.0;
                    for (int ei = 0; ei < aliveList.size(); ei++) {
                        EnemyState blocker = aliveList.get(ei);
                        if (blocker.name.equals(w.ownerName)) continue;
                        double dB = Point2D.distance(w.fireX, w.fireY, blocker.x, blocker.y);
                        if (dB > 25.0 && dB < d - 24.0) {
                            double bAng = absoluteBearing(w.fireX, w.fireY, blocker.x, blocker.y);
                            if (Math.abs(Utils.normalRelativeAngle(angNow - bAng)) < Math.atan(16.0 / dB)) {
                                occlusionMult = 0.20;
                                break;
                            }
                        }
                    }

                    double bDmg = 4.0 * w.bulletPower + (w.bulletPower > 1.0 ? 2.0 * (w.bulletPower - 1.0) : 0.0);
                    double weighted = (wd * w.meleeTargetLikelihood + 0.72 * strayDanger) * bDmg * occlusionMult;
                    if (weighted > waveMaxDanger[wi]) {
                        waveMaxDanger[wi] = weighted;
                    }
                    waveHitLogged[wi] = true;
                } else if (prevR > d + 25.5) {
                    clearedMask |= (1 << wi);
                    brokeAnyWaveThisLeg = true;
                }
            }

            boolean arrivedAtGoal = Point2D.distanceSq(cur.x, cur.y, goalX, goalY) <= 9.0 && Math.abs(cur.velocity) <= 0.5;
            // Wave-driven leg termination:
            // Depth 1 ends as soon as Wave 1 breaks (or all waves clear & arrived at goal, min 6 ticks)
            // Depth 2 ends as soon as all active waves clear & arrived at goal (or all waves clear after 18 ticks)
            if (stopOnFirstWaveBreak && brokeAnyWaveThisLeg && step >= 6) {
                break;
            }
            if ((numWaves == 0 || clearedMask == allMask) && (arrivedAtGoal ? step >= 6 : step >= 18)) {
                break;
            }
        }

        if (numWaves > 0) {
            for (int wi = 0; wi < numWaves; wi++) {
                if ((alreadyClearedMask & (1 << wi)) != 0) continue;
                double alreadyScored = (prevWaveDanger != null && wi < prevWaveDanger.length) ? prevWaveDanger[wi] : 0.0;
                if (waveHitLogged[wi]) {
                    waveDangerSum += Math.max(0.0, waveMaxDanger[wi] - alreadyScored);
                } else if (!stopOnFirstWaveBreak && alreadyScored <= 0.0) {
                    EnemyWave w = activeWaves.get(wi);
                    double gf = computeGuessFactor(w, cur.x, cur.y);
                    int bin = gfToBin(gf);
                    double bDmg = 4.0 * w.bulletPower + (w.bulletPower > 1.0 ? 2.0 * (w.bulletPower - 1.0) : 0.0);
                    waveDangerSum += 0.45 * (w.dangerBins[bin] / Math.max(1e-6, w.maxDangerBin)) * bDmg * w.meleeTargetLikelihood;
                }
            }
        }

        double avgPosRisk = posRiskSum / Math.max(1, actualTicks);
        double posRatio = avgPosRisk / startPosRisk;

        // Combined wave + positional leg objective: ((20 / totalWaveDamage) * waveDanger + posRatio) * (1 + posRatio)
        double waveTerm = (totalWaveDamage > 0.01) ? (20.0 / totalWaveDamage) * waveDangerSum : 0.0;
        double totalScore = (waveTerm + posRatio) * (1.0 + posRatio);
        return new MeleeLegResult(goalX, goalY, totalScore, cur, clearedMask, waveMaxDanger, path);
    }

    /** Fast primitive-array positional risk (consistent start/step scaling + open-corner preference). */
    private double computeScalarMeleePosRiskFast(
            double px, double py, double[] ex0, double[] ey0, double[] ex4, double[] ey4, double[] eRat, int nEn,
            boolean checkProjCollision, double maxCornerDist, double crowdScale, double surroundWeight
    ) {
        double risk = 0.0;
        double dirSumX = 0.0, dirSumY = 0.0, dirSumW = 0.0;
        double minEnemyDistSq = Double.POSITIVE_INFINITY;

        for (int i = 0; i < nEn; i++) {
            double dx = ex0[i] - px;
            double dy = ey0[i] - py;
            double dSqNow = dx * dx + dy * dy;
            double dSq = dSqNow;
            if (checkProjCollision) {
                double dx4 = ex4[i] - px;
                double dy4 = ey4[i] - py;
                double dSqP = dx4 * dx4 + dy4 * dy4;
                if (dSqP < dSq) dSq = dSqP;
            }

            double r = eRat[i] / Math.max(100.0, dSq);
            if (dSq < 2704.0) r += 100.0;       // < 52px: heavy collision avoidance
            if (dSq < 1369.0) r += 100000.0;    // < 37px: forbid ramming!
            risk += r;

            if (dSqNow < minEnemyDistSq) minEnemyDistSq = dSqNow;
            double d = Math.max(40.0, Math.sqrt(dSqNow));
            double invD = 1.0 / d;
            double invD2 = invD * invD;
            dirSumX += dx * invD2;
            dirSumY += dy * invD2;
            dirSumW += invD;
        }

        double surroundFactor = (dirSumW > 1e-9) ? clamp(1.0 - Math.hypot(dirSumX, dirSumY) / dirSumW, 0.0, 1.0) : 0.0;
        double surroundMult = 1.0 + surroundWeight * surroundFactor * surroundFactor;

        double minEnemyDist = Math.sqrt(minEnemyDistSq);
        double dxCorner = Math.min(px, bfWidth - px);
        double dyCorner = Math.min(py, bfHeight - py);
        double cornerNorm = clamp(Math.hypot(dxCorner, dyCorner) / Math.max(1.0, maxCornerDist), 0.0, 1.0);
        double openCornerFactor = clamp((minEnemyDist - 200.0) / 180.0, 0.0, 1.0);
        double cornerMult = 1.0 - (0.12 * crowdScale * openCornerFactor * (1.0 - cornerNorm));
        return risk * cornerMult * surroundMult;
    }

    private double cornerRisk(double x, double y) {
        double dx = Math.min(x, bfWidth - x);
        double dy = Math.min(y, bfHeight - y);
        double cornerDist = Math.hypot(dx, dy);
        if (cornerDist < 180.0) {
            return (180.0 - cornerDist) / 180.0;
        }
        return 0.0;
    }

    private boolean isInsideSafeMeleeField(double x, double y, double margin) {
        return x >= margin && x <= bfWidth - margin && y >= margin && y <= bfHeight - margin;
    }

    // =========================================================================
    // AI TARGETING & FIRING SYSTEM (MULTI-MODEL ADAM NN + ANTI-SURFER + DC + PIF)
    // =========================================================================
    private void updateGun(long time, EnemyState target) {
        if (getOthers() > 1) {
            updateMeleeMultiTargetGun(time, target);
            return;
        }
        if (target == null || !target.alive || (time - target.lastScanTime) > 10) {
            debugTargetPos = null;
            return;
        }

        // Exact next-tick position (T+1) computed by predictNextSelfPos() using our ACTUAL planned turn & velocity!
        double nextMyX = myNextX;
        double nextMyY = myNextY;

        long age = time - target.lastScanTime;
        double tx = target.x;
        double ty = target.y;
        double th = target.heading;
        for (int a = 0; a < age && a < 6; a++) {
            th = Utils.normalAbsoluteAngle(th + target.dHeading);
            tx = clamp(tx + Math.sin(th) * target.velocity, WALL_MARGIN, bfWidth - WALL_MARGIN);
            ty = clamp(ty + Math.cos(th) * target.velocity, WALL_MARGIN, bfHeight - WALL_MARGIN);
        }

        // Exact 1-Tick Pre-Fire Aim & Power Locking (< 0.008 rad error & zero firing parallax)
        boolean oneTickBeforeReady = (getGunHeat() > 0.0 && getGunHeat() <= getGunCoolingRate() + 1e-6);
        boolean readyToFire = (getGunHeat() == 0.0);
        boolean useLockedShot = readyToFire && hasLockedAim
                && (time - lockedAimTime <= 2)
                && (target.energy > 0.0)
                && (locked1v1Power > 0.0)
                && (getEnergy() > Math.min(locked1v1Power, 0.1) + 0.01)
                && Math.abs(Utils.normalRelativeAngle(lockedAimBearing - getGunHeadingRadians())) <= 0.008;

        double originX, originY, aimTx, aimTy;
        if (oneTickBeforeReady) {
            // Extrapolate target 1 tick forward to match our exact (myNextX, myNextY) firing origin on T+1!
            double pTh = Utils.normalAbsoluteAngle(th + target.dHeading);
            aimTx = clamp(tx + Math.sin(pTh) * target.velocity, WALL_MARGIN, bfWidth - WALL_MARGIN);
            aimTy = clamp(ty + Math.cos(pTh) * target.velocity, WALL_MARGIN, bfHeight - WALL_MARGIN);
            originX = nextMyX;
            originY = nextMyY;
        } else if (readyToFire) {
            originX = getX();
            originY = getY();
            aimTx = tx;
            aimTy = ty;
        } else {
            originX = nextMyX;
            originY = nextMyY;
            aimTx = tx;
            aimTy = ty;
        }
        debugTargetPos = new Point2D.Double(aimTx, aimTy);

        double distFromNext = Point2D.distance(originX, originY, aimTx, aimTy);
        double absBearing = absoluteBearing(originX, originY, aimTx, aimTy);
        int orbitDir = (target.lastOrbitDir != 0) ? target.lastOrbitDir : 1;

        EnemyModel model = enemyModels.computeIfAbsent(target.name, EnemyModel::new);

        if (useLockedShot && lockedPred != null) {
            double bulletPower = locked1v1Power;
            double killP = (target.energy <= 4.0) ? (target.energy / 4.0 + 0.005) : ((target.energy + 2.0) / 6.0 + 0.005);
            bulletPower = clamp(Math.min(bulletPower, killP), 0.1, Math.min(3.0, Math.max(0.1, getEnergy() - 0.01)));
            boolean lowEnergyHold = false;
            if (getEnergy() < 8.0 && getEnergy() > target.energy + 0.2) {
                double maxSpend = getEnergy() - target.energy - 0.15;
                if (maxSpend < 0.1) lowEnergyHold = true;
                else bulletPower = Math.min(bulletPower, maxSpend);
            }
            double killDmgNow = 4.0 * bulletPower + (bulletPower > 1.0 ? 2.0 * (bulletPower - 1.0) : 0.0);
            boolean canSurviveShot = (getEnergy() > bulletPower + 0.01) || (target.energy <= killDmgNow && getEnergy() > bulletPower);
            setTurnGunRightRadians(Utils.normalRelativeAngle(lockedAimBearing - getGunHeadingRadians()));
            debugLastAimAngle = lockedAimBearing;
            debugLastPower = bulletPower;
            hasLockedAim = false;
            locked1v1Power = -1.0;
            if (!lowEnergyHold && canSurviveShot) {
                Bullet fired = setFireBullet(bulletPower);
                boolean isReal = (fired != null);
                if (isReal) lastRealShotTime = time;
                // Extract fresh T+1 features & convert locked absolute VG bearings into exact T+1 orbitDir/absBearing GFs!
                double fireGapNormNow = clamp((time - lastRealShotTime) / 25.0, 0.0, 1.0);
                double[] freshFeats = extractFeatures(
                        target.history, originX, originY,
                        target.energy, getEnergy(),
                        bulletPower, getOthers(), 0,
                        model.lastRealExactGf, fireGapNormNow
                );
                GunPrediction exactPred = new GunPrediction();
                exactPred.probs = lockedPred.probs;
                exactPred.activeGunName = lockedPred.activeGunName;
                exactPred.gunGFs = new double[EnemyModel.NUM_GUNS];
                for (int g = 0; g < EnemyModel.NUM_GUNS; g++) {
                    double off = Utils.normalRelativeAngle(lockedVgBearings[g] - absBearing);
                    exactPred.gunGFs[g] = offsetToGF(off, orbitDir, lockedMeaFwd, lockedMeaRev);
                }
                exactPred.bestGF = offsetToGF(Utils.normalRelativeAngle(lockedAimBearing - absBearing), orbitDir, lockedMeaFwd, lockedMeaRev);
                spawnGunWave(target, fired, originX, originY, aimTx, aimTy, bulletPower,
                        lockedMeaFwd, lockedMeaRev, freshFeats, exactPred, isReal, false, time);
                if (isReal) {
                    model.realShots++;
                    model.recentShotWeight = model.recentShotWeight * 0.94 + 1.0;
                    model.recentHitSum = model.recentHitSum * 0.94;
                    model.myBulletSpeedSum = model.myBulletSpeedSum * 0.97 + (20.0 - 3.0 * bulletPower);
                    model.myBulletSpeedWeight = model.myBulletSpeedWeight * 0.97 + 1.0;
                    model.myShotDistSum = model.myShotDistSum * 0.97 + distFromNext;
                    model.myShotDistWeight = model.myShotDistWeight * 0.97 + 1.0;
                    model.dcPif1v1.markLastRealFire();
                }
            }
            return;
        }

        // CPU optimization: when gun is >3 ticks from cooling and not spawning a virtual wave,
        // keep turret tracked on target without running expensive 12-gun k-NN queries (3x faster, zero skipped turns!).
        if (getGunHeat() > 0.31 && (time % 2 != 0)) {
            setTurnGunRightRadians(Utils.normalRelativeAngle(absBearing - getGunHeadingRadians()));
            return;
        }

        double bulletPower = chooseBulletPower(target, distFromNext, model);
        double bulletSpeed = 20.0 - 3.0 * bulletPower;
        double[] meaBounds = computePreciseMEABounds(
                originX, originY, aimTx, aimTy, th, target.velocity,
                absBearing, orbitDir, bulletSpeed
        );
        double meaFwd = meaBounds[0];
        double meaRev = meaBounds[1];
        debugLastPower = bulletPower;
        debugLastMeaFwd = meaFwd;
        debugLastMeaRev = meaRev;

        // Extract full 23-dimensional feature vector (including sequential lastRealExactGf & timeSinceLastRealFire!)
        double fireGapNorm = clamp((time - lastRealShotTime) / 25.0, 0.0, 1.0);
        double[] features = extractFeatures(
                target.history, originX, originY,
                target.energy, getEnergy(),
                bulletPower, getOthers(), 0,
                model.lastRealExactGf, fireGapNorm
        );
        System.arraycopy(features, 0, debugLastGunFeatures, 0, NUM_FEATURES);

        // Compute 1v1 10-feat DC-PIF (All-Ticks + Real-Fire-Only Anti-Surfer!) & Circular Kinematic distributions
        double avgMea = Math.max(0.06, 0.5 * (meaFwd + meaRev));
        double halfBotGF = Math.atan(18.0 / Math.max(36.0, distFromNext)) / avgMea;
        boolean isMelee = getOthers() > 1;
        double[] pifContOut = new double[]{Double.NaN};
        double[] asPifContOut = new double[]{Double.NaN};
        double[] pPIF = (!isMelee && model.dcPif1v1.count >= 16)
                ? model.dcPif1v1.predict(
                        getRoundNum(), time, features, target.lastMoveDir, orbitDir,
                        aimTx, aimTy, th, originX, originY, bulletSpeed, absBearing, meaFwd, meaRev,
                        halfBotGF, fieldRect, false, pifContOut
                )
                : model.pifMatcher.predict(
                        aimTx, aimTy, th, target.velocity,
                        originX, originY, bulletSpeed,
                        absBearing, orbitDir, meaFwd, meaRev, fieldRect
                );
        double[] pAsPIF = (!isMelee && model.dcPif1v1.realFireCount >= 6)
                ? model.dcPif1v1.predict(
                        getRoundNum(), time, features, target.lastMoveDir, orbitDir,
                        aimTx, aimTy, th, originX, originY, bulletSpeed, absBearing, meaFwd, meaRev,
                        halfBotGF, fieldRect, true, asPifContOut
                )
                : pPIF;
        double[] pCirc = predictCircularDistribution(
                aimTx, aimTy, th, target.velocity, target.dHeading,
                originX, originY, bulletSpeed,
                absBearing, orbitDir, meaFwd, meaRev
        );
        double[] pGlobalMelee = (isMelee && globalMeleeNN != null && globalMeleeNN.trainSteps >= 12)
                ? globalMeleeNN.predict(features) : null;

        // Query 12-Gun AI Portfolio
        GunPrediction pred = model.predictGun(
                features, pPIF, pAsPIF, pifContOut[0], asPifContOut[0], pCirc, pGlobalMelee, halfBotGF,
                originX, originY, distFromNext, absBearing, orbitDir, meaFwd, meaRev, fieldRect,
                isMelee
        );
        System.arraycopy(pred.probs, 0, debugLastGunProbs, 0, NUM_BINS);
        debugActiveGunName = pred.activeGunName;

        double bestGF = pred.bestGF;
        // Active Bullet Shadowing: right before firing, check if a high-value
        // aim angle casts a protective bullet shadow across our incoming Wave-1 surf danger!
        if (!isMelee && getGunHeat() <= 0.11 && lastPlannedWave1 != null && enemyWaves.contains(lastPlannedWave1)) {
            bestGF = applyActiveBulletShadowing(
                    bestGF, pred, model, originX, originY, bulletPower, bulletSpeed,
                    absBearing, orbitDir, meaFwd, meaRev, time
            );
        }
        double aimAngle = gfToAngle(absBearing, orbitDir, bestGF, meaFwd, meaRev);
        debugLastAimAngle = aimAngle;

        if ((oneTickBeforeReady || readyToFire) && !isMelee) {
            hasLockedAim = true;
            lockedAimTime = time;
            lockedAimBearing = aimAngle;
            locked1v1Power = bulletPower;
            lockedMeaFwd = meaFwd;
            lockedMeaRev = meaRev;
            for (int g = 0; g < EnemyModel.NUM_GUNS; g++) {
                lockedVgBearings[g] = gfToAngle(absBearing, orbitDir, pred.gunGFs[g], meaFwd, meaRev);
            }
            lockedPred = pred;
        }

        double gunTurn = Utils.normalRelativeAngle(aimAngle - getGunHeadingRadians());
        setTurnGunRightRadians(gunTurn);

        // Low-energy lead protection: never surrender a winning HP lead under 8 HP
        boolean lowEnergyHold = false;
        if (!isMelee && getEnergy() < 8.0 && getEnergy() > target.energy + 0.2) {
            double maxSpend = getEnergy() - target.energy - 0.15;
            if (maxSpend < 0.1) lowEnergyHold = true;
            else bulletPower = Math.min(bulletPower, maxSpend);
        }

        // Fire when gun is cool, crisply aligned (pre-aimed shots fire at <=0.008 rad via useLockedShot!), and safe energy
        double botHalfAng = Math.atan((isMelee ? 28.0 : 20.0) / Math.max(40.0, distFromNext));
        double alignTol = isMelee ? Math.max(botHalfAng * 1.35, 0.065) : Math.max(botHalfAng * 0.55, 0.018);
        int maxScanAge = isMelee ? 5 : 2;
        double killDmgNow = 4.0 * bulletPower + (bulletPower > 1.0 ? 2.0 * (bulletPower - 1.0) : 0.0);
        boolean energySafe = ((getEnergy() > bulletPower + 0.01) || (target.energy <= killDmgNow && getEnergy() > bulletPower)) && !lowEnergyHold;
        boolean shouldFire = getGunHeat() == 0.0
                && Math.abs(gunTurn) <= alignTol
                && energySafe
                && age <= maxScanAge;

        if (shouldFire) {
            Bullet fired = setFireBullet(bulletPower);
            boolean isReal = (fired != null);
            hasLockedAim = false;
            locked1v1Power = -1.0;
            if (isReal) lastRealShotTime = time;
            spawnGunWave(target, fired, originX, originY, aimTx, aimTy, bulletPower, meaFwd, meaRev, features, pred, isReal, isMelee, time);
            if (isReal) {
                model.realShots++;
                model.recentShotWeight = model.recentShotWeight * 0.94 + 1.0;
                model.recentHitSum = model.recentHitSum * 0.94;
                model.myBulletSpeedSum = model.myBulletSpeedSum * 0.97 + (20.0 - 3.0 * bulletPower);
                model.myBulletSpeedWeight = model.myBulletSpeedWeight * 0.97 + 1.0;
                model.myShotDistSum = model.myShotDistSum * 0.97 + distFromNext;
                model.myShotDistWeight = model.myShotDistWeight * 0.97 + 1.0;
                model.dcPif1v1.markLastRealFire();
            }
        } else if (time % 2 == 0 && age <= 2) {
            // Virtual learning waves every 2 ticks for rapid MainNN / MainDC / SweepAS training
            spawnGunWave(target, null, originX, originY, aimTx, aimTy, bulletPower, meaFwd, meaRev, features, pred, false, isMelee, time);
        }
    }

    /** Active Bullet Shadowing: chooses a firing GF that maximizes aimProb / danger^exp. */
    private double applyActiveBulletShadowing(
            double primaryGF, GunPrediction pred, EnemyModel model,
            double myNextX, double myNextY, double bulletPower, double bulletSpeed,
            double absBearing, int orbitDir, double meaFwd, double meaRev, long time
    ) {
        EnemyWave w = lastPlannedWave1;
        if (w == null || w.dangerBins == null) return primaryGF;
        double baseDanger = integrateWaveDanger(w, lastPlannedWave1MinGF, lastPlannedWave1MaxGF);
        if (baseDanger < 0.03) return primaryGF; // already super safe, no need to shadow!

        // Build candidate GFs: primaryGF, distinct portfolio GFs, plus exact intercept GF to block incoming bullet at planned end!
        List<Double> cands = new ArrayList<>(14);
        cands.add(primaryGF);
        for (double gf : pred.gunGFs) {
            boolean dup = false;
            for (double c : cands) {
                if (Math.abs(c - gf) < 0.03) { dup = true; break; }
            }
            if (!dup) cands.add(gf);
        }
        // Compute exact firing angle that intercepts the incoming bullet aimed at our planned Wave-1 landing point!
        double incomingAng = absoluteBearing(w.fireX, w.fireY, lastPlannedWave1EndX, lastPlannedWave1EndY);
        double vx = Math.sin(incomingAng) * w.bulletSpeed;
        double vy = Math.cos(incomingAng) * w.bulletSpeed;
        long startT = time + 1;
        for (int t = 1; t <= 42; t++) {
            double r = (startT + t - w.fireTime) * w.bulletSpeed;
            double ix = w.fireX + Math.sin(incomingAng) * r;
            double iy = w.fireY + Math.cos(incomingAng) * r;
            if (!fieldRect.contains(ix, iy)) break;
            double myDist = Point2D.distance(myNextX, myNextY, ix, iy);
            if (Math.abs(myDist - t * bulletSpeed) <= bulletSpeed * 0.85) {
                double fireAng = absoluteBearing(myNextX, myNextY, ix, iy);
                double shGF = offsetToGF(Utils.normalRelativeAngle(fireAng - absBearing), orbitDir, meaFwd, meaRev);
                if (Math.abs(shGF) <= 0.99) cands.add(shGF);
                break;
            }
        }

        double eHr = Math.max(0.04, model.getSmoothedEnemyHitRate());
        double myHr = Math.max(0.04, model.getBlendedMyHitRate());
        // Gentle shadowing exponent: break ties between legitimate high-probability shots — NEVER throw a shot into empty air!
        double shadowExp = clamp(0.65 * Math.pow((eHr / myHr) * (model.enemyBulletPower / Math.max(0.2, bulletPower)), 0.20), 0.35, 0.95);

        double maxP = 1e-6;
        for (double p : pred.probs) if (p > maxP) maxP = p;

        double bestGF = primaryGF;
        double bestScore = -1.0;
        for (double gf : cands) {
            double rawProb = pred.probs[gfToBin(gf)] / maxP;
            // Never deviate from primaryGF to a low-probability empty-air shadow angle!
            if (Math.abs(gf - primaryGF) > 1e-6 && rawProb < 0.45) continue;
            double aimProb = Math.max(0.35, rawProb);
            double fireAng = gfToAngle(absBearing, orbitDir, gf, meaFwd, meaRev);
            // Check where this bullet would cast a shadow on Wave 1
            double bvx = Math.sin(fireAng) * bulletSpeed;
            double bvy = Math.cos(fireAng) * bulletSpeed;
            double prevDiff = Point2D.distance(w.fireX, w.fireY, myNextX, myNextY) - (startT - w.fireTime) * w.bulletSpeed;
            double shLo = 2.0, shHi = -2.0;
            for (int t = 1; t <= 48; t++) {
                double nx = myNextX + bvx * t;
                double ny = myNextY + bvy * t;
                if (!fieldRect.contains(nx, ny)) break;
                double waveR = (startT + t - w.fireTime) * w.bulletSpeed;
                double d = Point2D.distance(w.fireX, w.fireY, nx, ny);
                double diff = d - waveR;
                if ((prevDiff >= 0.0 && diff <= 0.0) || (prevDiff <= 0.0 && diff >= 0.0)) {
                    double frac = Math.abs(prevDiff) / Math.max(1e-6, Math.abs(prevDiff) + Math.abs(diff));
                    double ix = (myNextX + bvx * (t - 1)) + bvx * frac;
                    double iy = (myNextY + bvy * (t - 1)) + bvy * frac;
                    double hitGF = computeGuessFactor(w, ix, iy);
                    double hs = Math.max(0.035, Math.atan(10.0 / Math.max(40.0, d)) / Math.max(0.05, 0.5 * (w.meaFwd + w.meaRev)));
                    shLo = hitGF - hs;
                    shHi = hitGF + hs;
                    break;
                }
                prevDiff = diff;
            }
            double dAfter = baseDanger;
            if (shHi > shLo && shHi >= lastPlannedWave1MinGF && shLo <= lastPlannedWave1MaxGF) {
                // Recompute Wave-1 danger with this candidate bullet's shadow applied!
                double[] tmpSh = new double[]{clamp(shLo, -1.0, 1.0), clamp(shHi, -1.0, 1.0)};
                w.shadows.add(tmpSh);
                dAfter = integrateWaveDanger(w, lastPlannedWave1MinGF, lastPlannedWave1MaxGF);
                w.shadows.remove(w.shadows.size() - 1);
            }
            double score = aimProb / Math.pow(Math.max(0.035, dAfter), shadowExp);
            if (Math.abs(gf - primaryGF) < 1e-6) score *= 1.06; // prefer pure offensive peak unless shadow gain is real
            if (score > bestScore) {
                bestScore = score;
                bestGF = gf;
            }
        }
        return bestGF;
    }

    /**
     * Multi-Target Area-Targeting Melee Gun (12-Dim L2-KDTree DC-PIF + SwiGLU-RMSNorm NN + Dual-Layer Sweep-Line):
     *  1) Uses unified Melee bullet power (1320/dist + cluster/hit-probability boosting + cluster-backstop kill-cap)
     *     so all living opponents are predicted at a consistent bullet speed, enabling collateral hits.
     *  2) For every living enemy, generates an exact 2D sub-tick Play-It-Forward point cloud using
     *     12-dim reflection-invariant Melee features (walls + nearest neighbor + alive-opponent count),
     *     refined by our 23-feature SwiGLU-RMSNorm AdamW Residual Neural Networks.
     *  3) Runs an O(N log N) Dual-Layer Angular Sweep-Line combining exact +/-18px hitboxes, +/-54px
     *     soft-envelope PIF cluster overlap, backstop firing-corridor density, 2D spatial cluster density,
     *     per-target online hit-rate focus, kill-steal bonus weighting, 3-tick pre-fire sector lock,
     *     and zero-wasted-tick instant-fire execution.
     */
    private void updateMeleeMultiTargetGun(long time, EnemyState fallbackTarget) {
        double gunH = getGunHeadingRadians();
        double myE = getEnergy();

        // Exact 1-Tick Pre-Fire Locked Execution (fires dead-center at ~0.0 rad error!)
        EnemyState lockTarget = (meleeLockTargetName != null) ? enemies.get(meleeLockTargetName) : null;
        if (getGunHeat() == 0.0 && hasMeleeLock && (time - meleeLockTime) <= 1
                && (lockTarget == null || lockTarget.alive)
                && myE > meleeLockPower + 0.02 && meleeLockPower >= 0.1) {
            double lockTurn = Utils.normalRelativeAngle(meleeLockAngle - gunH);
            setTurnGunRightRadians(lockTurn);
            if (Math.abs(lockTurn) <= 0.038) {
                Bullet fired = setFireBullet(meleeLockPower);
                boolean isReal = (fired != null);
                hasMeleeLock = false;
                debugLastAimAngle = meleeLockAngle;
                debugLastPower = meleeLockPower;
                EnemyState chosen = (meleeLockTargetName != null) ? enemies.get(meleeLockTargetName) : fallbackTarget;
                if (isReal && fired != null) {
                    for (EnemyWave ew : enemyWaves) {
                        if (ew.isMeleeWave) castBulletShadowOntoWave(fired, ew, time);
                    }
                }
                if (isReal && chosen != null && chosen.alive) {
                    EnemyModel cm = enemyModels.computeIfAbsent(chosen.name, EnemyModel::new);
                    cm.meleeShots++;
                    cm.meleeRecentShots = cm.meleeRecentShots * 0.94 + 1.0;
                    cm.meleeRecentHits = cm.meleeRecentHits * 0.94;
                    double[] feats = extractFeatures(chosen.history, getX(), getY(), chosen.energy, myE, meleeLockPower, getOthers(), 0);
                    double naiveMEA = Math.asin(Math.min(1.0, 8.0 / (20.0 - 3.0 * meleeLockPower)));
                    GunPrediction dummyPred = new GunPrediction();
                    dummyPred.gunGFs = new double[EnemyModel.NUM_GUNS];
                    spawnGunWave(chosen, fired, getX(), getY(), chosen.x, chosen.y, meleeLockPower,
                            naiveMEA, naiveMEA, feats, dummyPred, true, true, time);
                }
                return;
            }
        }
        hasMeleeLock = false;

        boolean oneTickBeforeReady = (getGunHeat() > 0.0 && getGunHeat() <= getGunCoolingRate() + 1e-6);
        double nextMyX = oneTickBeforeReady ? myNextX : getX();
        double nextMyY = oneTickBeforeReady ? myNextY : getY();
        long aimFireTime = oneTickBeforeReady ? (time + 1) : time;

        // 1) Collect ALL living recently-scanned enemies
        List<EnemyState> candidates = new ArrayList<>();
        double closestDist = Double.POSITIVE_INFINITY;
        double maxEnemyE = 0.0;
        for (EnemyState st : enemies.values()) {
            if (!st.alive) continue;
            long age = time - st.lastScanTime;
            if (age > 24) continue;
            double d = Point2D.distance(nextMyX, nextMyY, st.x, st.y);
            if (d < closestDist) closestDist = d;
            if (st.energy > maxEnemyE) maxEnemyE = st.energy;
            candidates.add(st);
        }
        if (candidates.isEmpty()) {
            debugTargetPos = null;
            debugMeleePifPoints.clear();
            return;
        }
        candidates.sort(Comparator.comparingDouble(st -> Point2D.distance(nextMyX, nextMyY, st.x, st.y)));
        int evalCount = candidates.size();
        int othersNow = getOthers();

        // 2) Provisional unified Melee bullet power (1500/effDist + Area-Targeting corridor refinement on Pass 2)
        double bulletPower = computeMeleeTargetPower(candidates.get(0), closestDist, closestDist, myE, maxEnemyE, othersNow, 0.30, 0.0, candidates.get(0).energy);
        bulletPower = clamp(bulletPower, 0.1, 2.999);

        // Two-pass exact target-specific power & Area-Targeting sweep-line + zero-wasted-tick instant-fire!
        double bestAngle = 0.0;
        double bestRawPAny = 0.0;
        double bestCorridorDensity = 0.0;
        double bestCorridorMaxE = 0.0;
        double bestSpatialDensity = 0.0;
        double gunAngleScore = -1.0;
        double gunAngleRawP = 0.0;
        double gunAngleCorridor = 0.0;
        double gunAngleCorridorMaxE = 0.0;
        int gunAngleOwnerIdx = 0;
        double bestSweepScore = -1.0;
        int bestOwnerIdx = 0;
        EnemyState[] evalEnemies = new EnemyState[evalCount];
        double[] evalTx = new double[evalCount];
        double[] evalTy = new double[evalCount];
        double[] cloudCx = new double[evalCount];
        double[] cloudCy = new double[evalCount];
        double[] cloudDist = new double[evalCount];
        double[] spatialCluster = new double[evalCount];
        double[] evalMeaFwd = new double[evalCount];
        double[] evalMeaRev = new double[evalCount];
        double[][] evalFeats = new double[evalCount][];
        double[][] evalNNProbs = new double[evalCount][];
        int roundNum = getRoundNum();

        for (int pass = 0; pass < 2; pass++) {
            double bulletSpeed = 20.0 - 3.0 * bulletPower;
            double bulletDamage = 4.0 * bulletPower + (bulletPower > 1.0 ? 2.0 * (bulletPower - 1.0) : 0.0);
            debugLastPower = bulletPower;

            List<SweepEvent> sweepEvents = new ArrayList<>(evalCount * 140);
            double[] initialActive = new double[evalCount];
            double[] initialSoftActive = new double[evalCount];
            double[] enemyValueMult = new double[evalCount];
            debugMeleePifPoints.clear();

            for (int idx = 0; idx < evalCount; idx++) {
                EnemyState st = candidates.get(idx);
                evalEnemies[idx] = st;
                EnemyModel model = enemyModels.computeIfAbsent(st.name, EnemyModel::new);

                long age = time - st.lastScanTime;
                double tx = st.x;
                double ty = st.y;
                double th = st.heading;
                for (int a = 0; a < age && a < 6; a++) {
                    th = Utils.normalAbsoluteAngle(th + st.dHeading);
                    tx = clamp(tx + Math.sin(th) * st.velocity, WALL_MARGIN, bfWidth - WALL_MARGIN);
                    ty = clamp(ty + Math.cos(th) * st.velocity, WALL_MARGIN, bfHeight - WALL_MARGIN);
                }
                evalTx[idx] = tx;
                evalTy[idx] = ty;

                double dist = Point2D.distance(nextMyX, nextMyY, tx, ty);
                double absBearing = absoluteBearing(nextMyX, nextMyY, tx, ty);
                int orbitDir = (st.lastOrbitDir != 0) ? st.lastOrbitDir : 1;
                double naiveMEA = Math.asin(Math.min(1.0, 8.0 / bulletSpeed));
                evalMeaFwd[idx] = naiveMEA;
                evalMeaRev[idx] = naiveMEA;

                double[] features = extractFeatures(st.history, nextMyX, nextMyY, st.energy, myE, bulletPower, othersNow, 0);
                evalFeats[idx] = features;
                double[] nnProbs = model.mainGunNN.predict(features);
                if (globalMeleeNN != null && globalMeleeNN.trainSteps >= 12 && model.mainGunNN.trainSteps < 30) {
                    double[] gProbs = globalMeleeNN.predict(features);
                    double gW = clamp(1.0 - model.mainGunNN.trainSteps / 30.0, 0.0, 0.65);
                    for (int b = 0; b < NUM_BINS; b++) {
                        nnProbs[b] = (1.0 - gW) * nnProbs[b] + gW * gProbs[b];
                    }
                }
                evalNNProbs[idx] = nnProbs;
                double maxNN = 1e-6;
                for (double p : nnProbs) if (p > maxNN) maxNN = p;

                List<PifPoint> cloud = model.meleePif.predictCloud(
                        roundNum, aimFireTime, nextMyX, nextMyY, bulletSpeed, fieldRect,
                        tx, ty, th, st.velocity, st.dHeading
                );

                boolean nnReady = (model.mainGunNN.trainSteps >= 12 || (globalMeleeNN != null && globalMeleeNN.trainSteps >= 25));
                double nnConf = Math.max(model.mainGunNN.lastConfidence,
                        (globalMeleeNN != null && model.mainGunNN.trainSteps < 30) ? globalMeleeNN.lastConfidence * 0.75 : 0.0);
                double nnAlpha = 0.10 + 0.18 * nnConf;
                double sumW = 0.0;
                if (nnReady) {
                    for (PifPoint pt : cloud) {
                        double pAng = absoluteBearing(nextMyX, nextMyY, pt.x, pt.y);
                        double off = Utils.normalRelativeAngle(pAng - absBearing);
                        double gf = clamp((off * orbitDir) / Math.max(0.06, naiveMEA), -1.0, 1.0);
                        double nnNorm = nnProbs[gfToBin(gf)] / maxNN;
                        pt.w *= ((1.0 - nnAlpha) + 2.0 * nnAlpha * nnNorm);
                        sumW += pt.w;
                    }
                } else {
                    for (PifPoint pt : cloud) sumW += pt.w;
                }
                if (sumW <= 1e-12) continue;

                // Let exact physical angular width atan(18/d) reflect distance naturally + online per-target hit-rate & leader focus!
                double ageDiscount = Math.pow(0.96, Math.min(15, age));
                double hrFocus = 0.82 + 0.36 * clamp(model.getMeleeHitRate() / 0.22, 0.45, 1.55);
                double killMult = 1.0;
                if (st.energy <= bulletDamage + 0.5) {
                    double expectedBonus = 0.20 * (st.myDamageDealt + st.energy);
                    killMult = 1.50 + clamp(expectedBonus / 16.0, 0.0, 0.50);
                } else if (st.energy < 22.0) {
                    killMult = 1.14;
                } else if (st.energy >= 68.0) {
                    killMult = 1.08;
                }
                // Gentle turret-stability hysteresis while cooling down prevents 180-deg flip-flopping!
                double stabMult = (getGunHeat() > 0.25 && st.name.equals(primaryTargetName)) ? 1.12 : 1.0;
                enemyValueMult[idx] = ageDiscount * killMult * hrFocus * stabMult;

                double invSumW = 1.0 / sumW;
                double cxSum = 0.0, cySum = 0.0;
                for (PifPoint pt : cloud) {
                    double prob = pt.w * invSumW;
                    cxSum += prob * pt.x;
                    cySum += prob * pt.y;
                    double d = Point2D.distance(nextMyX, nextMyY, pt.x, pt.y);
                    if (d < 1.0) continue;
                    double ang = Utils.normalRelativeAngle(absoluteBearing(nextMyX, nextMyY, pt.x, pt.y));
                    double halfW = Math.min(Math.PI * 0.48, Math.atan(18.0 / d));

                    double lo = Utils.normalRelativeAngle(ang - halfW);
                    double hi = Utils.normalRelativeAngle(ang + halfW);
                    sweepEvents.add(new SweepEvent(lo, prob, idx, false));
                    sweepEvents.add(new SweepEvent(hi, -prob, idx, false));
                    if (lo > hi) {
                        initialActive[idx] += prob;
                    }
                    // Dual-Layer Area-Targeting Soft Envelope (+-54px = 3x bot width around every PIF prediction!)
                    // Captures exact angular cluster density directly from multi-enemy PIF probability clouds!
                    if (evalCount >= 2) {
                        double softHalfW = Math.min(Math.PI * 0.48, Math.atan(54.0 / d));
                        double sLo = Utils.normalRelativeAngle(ang - softHalfW);
                        double sHi = Utils.normalRelativeAngle(ang + softHalfW);
                        sweepEvents.add(new SweepEvent(sLo, prob, idx, true));
                        sweepEvents.add(new SweepEvent(sHi, -prob, idx, true));
                        if (sLo > sHi) {
                            initialSoftActive[idx] += prob;
                        }
                    }
                    if (pass == 0 && prob > 0.018 && debugMeleePifPoints.size() < 140) {
                        debugMeleePifPoints.add(new double[]{pt.x, pt.y, clamp(prob * 10.0, 0.15, 1.0)});
                    }
                }
                cloudCx[idx] = cxSum;
                cloudCy[idx] = cySum;
                cloudDist[idx] = Point2D.distance(nextMyX, nextMyY, cxSum, cySum);
            }

            if (sweepEvents.isEmpty()) {
                debugTargetPos = null;
                debugClusterDensity = 0.0;
                return;
            }

            // Area Targeting Stage 1: Distance-Calibrated 2D Spatial Cluster Density around each enemy's predicted centroid!
            final double invTwoClusterVar = 1.0 / (2.0 * 210.0 * 210.0);
            for (int a = 0; a < evalCount; a++) {
                double sc = 0.0;
                double distScaleA = clamp(390.0 / Math.max(160.0, cloudDist[a]), 0.30, 1.25);
                for (int b = 0; b < evalCount; b++) {
                    if (a == b) continue;
                    double dSq = Point2D.distanceSq(cloudCx[a], cloudCy[a], cloudCx[b], cloudCy[b]);
                    if (dSq < 250000.0) {
                        sc += distScaleA * Math.exp(-dSq * invTwoClusterVar);
                    }
                }
                spatialCluster[a] = sc;
            }

            sweepEvents.sort(Comparator.comparingDouble(ev -> ev.angle));
            double[] running = Arrays.copyOf(initialActive, evalCount);
            double[] softRunning = Arrays.copyOf(initialSoftActive, evalCount);
            double bestScore = -1.0;
            double bestStartAng = 0.0;
            double bestEndAng = 0.0;
            bestOwnerIdx = 0;
            bestRawPAny = 0.0;
            bestCorridorDensity = 0.0;
            bestCorridorMaxE = 0.0;
            bestSpatialDensity = 0.0;
            gunAngleScore = -1.0;
            gunAngleRawP = 0.0;
            gunAngleCorridor = 0.0;
            gunAngleCorridorMaxE = 0.0;
            gunAngleOwnerIdx = 0;

            final double invTwoCorrVar = 1.0 / (2.0 * 80.0 * 80.0);
            int numEv = sweepEvents.size();
            for (int i = 0; i < numEv; i++) {
                SweepEvent ev = sweepEvents.get(i);
                if (ev.isSoft) {
                    softRunning[ev.enemyIdx] += ev.delta;
                } else {
                    running[ev.enemyIdx] += ev.delta;
                }
                SweepEvent nextEv = sweepEvents.get((i + 1) % numEv);
                double span = (i + 1 < numEv)
                        ? (nextEv.angle - ev.angle)
                        : ((nextEv.angle + 2.0 * Math.PI) - ev.angle);
                if (span < 1e-6) continue;

                double missAllWeighted = 1.0;
                double missAllRaw = 1.0;
                double weightedSum = 0.0;
                int topIdx = 0;
                double topVal = -1.0;
                int multiBotCount = 0;
                for (int e = 0; e < evalCount; e++) {
                    double p = clamp(running[e], 0.0, 0.995);
                    if (p > 1e-6) {
                        if (p > 0.035) multiBotCount++;
                        missAllRaw *= (1.0 - p);
                        double wp = p * enemyValueMult[e];
                        missAllWeighted *= (1.0 - clamp(wp, 0.0, 0.995));
                        weightedSum += wp;
                        if (wp > topVal) {
                            topVal = wp;
                            topIdx = e;
                        }
                    }
                }
                if (topVal <= 1e-6) continue;
                double pAny = 1.0 - missAllWeighted;
                double rawPAny = 1.0 - missAllRaw;

                // Dual-Layer Soft-Envelope Area Mass: exact PIF probability mass of OTHER clustered enemies within +-54px of this ray!
                double softOthersMass = 0.0;
                for (int e = 0; e < evalCount; e++) {
                    if (e == topIdx) continue;
                    double sp = clamp(softRunning[e], 0.0, 1.0);
                    if (sp > 0.02) {
                        double distW = clamp(400.0 / Math.max(160.0, cloudDist[e]), 0.30, 1.25);
                        softOthersMass += sp * distW;
                    }
                }

                // Area Targeting Stage 2: Distance-Calibrated Firing-Corridor Backstop Density along ray midA!
                double midA = Utils.normalAbsoluteAngle(ev.angle + 0.5 * span);
                double sinA = Math.sin(midA);
                double cosA = Math.cos(midA);
                double corridorDensity = 0.0;
                double corridorMaxE = evalEnemies[topIdx].energy;
                double topDist = cloudDist[topIdx];
                for (int j = 0; j < evalCount; j++) {
                    if (j == topIdx) continue;
                    double rx = cloudCx[j] - nextMyX;
                    double ry = cloudCy[j] - nextMyY;
                    double along = rx * sinA + ry * cosA;
                    if (along > 40.0) {
                        double perp = Math.abs(rx * cosA - ry * sinA);
                        if (perp < 165.0) {
                            double backstopW = (along >= topDist - 25.0) ? 1.15 : 0.70;
                            double distW = clamp(390.0 / Math.max(160.0, along), 0.28, 1.25);
                            double cTerm = backstopW * distW * Math.exp(-(perp * perp) * invTwoCorrVar);
                            corridorDensity += cTerm;
                            if (cTerm >= 0.25 && evalEnemies[j].energy > corridorMaxE) {
                                corridorMaxE = evalEnemies[j].energy;
                            }
                        }
                    }
                }

                // Unified Area-Targeting Cluster Density = Soft-Envelope PIF Cloud Overlap + Corridor Backstops + Spatial Cluster!
                double combinedAreaDensity = 0.60 * softOthersMass + 0.55 * corridorDensity;
                double estP = clamp(1320.0 / Math.max(80.0, topDist), 0.8, 2.999);
                double estDmgNorm = (4.0 * estP + (estP > 1.0 ? 2.0 * (estP - 1.0) : 0.0)) / 12.0;
                double multiBotBoost = 1.0 + 0.25 * Math.max(0, multiBotCount - 1);
                double areaBoost = 1.0 + 0.30 * Math.min(2.6, combinedAreaDensity) + 0.14 * Math.min(2.4, spatialCluster[topIdx]);
                double rawScore = (0.58 * pAny + 0.42 * weightedSum) * multiBotBoost * areaBoost * (0.80 + 0.20 * estDmgNorm);

                double ghNow = getGunHeat();
                double angDiffFromGun = Math.abs(Utils.normalRelativeAngle(midA - gunH));
                // Check if our turret is ALREADY aimed directly into this PIF peak/cluster interval for zero-wasted-tick firing!
                if (ghNow == 0.0 && angDiffFromGun <= Math.max(0.034, 0.5 * span + 0.015) && rawScore > gunAngleScore) {
                    gunAngleScore = rawScore;
                    gunAngleRawP = rawPAny;
                    gunAngleCorridor = combinedAreaDensity;
                    gunAngleCorridorMaxE = corridorMaxE;
                    gunAngleOwnerIdx = topIdx;
                }
                // Free global Area-Targeting turret rotation during cooldown; strong DPS lock when ready (gh <= 0.11)!
                double coolTicks = (ghNow <= 0.0) ? 0.0 : Math.ceil(ghNow / Math.max(0.01, getGunCoolingRate()));
                double turnTicks = angDiffFromGun / Rules.GUN_TURN_RATE_RADIANS;
                double wastedTicks = Math.max(0.0, turnTicks - coolTicks);
                double turnScale = (ghNow == 0.0) ? 4.0 : ((ghNow <= 0.15) ? 5.5 : ((ghNow <= 0.30) ? 8.0 : 12.0));
                double preFireLock = (ghNow <= 0.30 && angDiffFromGun <= 0.55) ? 1.28 : 1.0;
                double score = rawScore * preFireLock * (turnScale / (turnScale + wastedTicks));
                if (score > bestScore) {
                    bestScore = score;
                    bestStartAng = ev.angle;
                    bestEndAng = ev.angle + span;
                    bestOwnerIdx = topIdx;
                    bestRawPAny = rawPAny;
                    bestCorridorDensity = combinedAreaDensity;
                    bestCorridorMaxE = corridorMaxE;
                    bestSpatialDensity = spatialCluster[topIdx];
                }
            }
            bestSweepScore = bestScore;
            bestAngle = Utils.normalAbsoluteAngle(bestStartAng + 0.5 * (bestEndAng - bestStartAng));

            if (pass == 0) {
                EnemyState winTarget = evalEnemies[bestOwnerIdx];
                double winDist = Point2D.distance(nextMyX, nextMyY, evalTx[bestOwnerIdx], evalTy[bestOwnerIdx]);
                double effHitP = clamp(bestRawPAny * (1.0 + 0.35 * bestCorridorDensity), 0.0, 0.95);
                double exactP = computeMeleeTargetPower(winTarget, winDist, closestDist, myE, maxEnemyE, othersNow, effHitP, bestCorridorDensity, bestCorridorMaxE);
                if (Math.abs(exactP - bulletPower) <= 0.12) {
                    bulletPower = exactP;
                    break;
                }
                bulletPower = exactP;
            }
        }

        // Zero-Wasted-Tick Instant-Fire: if gunHeat == 0 and aligned on a strong peak/cluster, shoot NOW!
        if (getGunHeat() == 0.0 && gunAngleScore >= 0.62 * bestSweepScore && gunAngleRawP >= 0.09) {
            bestAngle = gunH;
            bestOwnerIdx = gunAngleOwnerIdx;
            bestRawPAny = gunAngleRawP;
            bestCorridorDensity = gunAngleCorridor;
            bestCorridorMaxE = gunAngleCorridorMaxE;
            bestSpatialDensity = spatialCluster[gunAngleOwnerIdx];
            double gDist = Point2D.distance(nextMyX, nextMyY, evalTx[bestOwnerIdx], evalTy[bestOwnerIdx]);
            double gEffP = clamp(bestRawPAny * (1.0 + 0.35 * bestCorridorDensity), 0.0, 0.95);
            bulletPower = computeMeleeTargetPower(evalEnemies[bestOwnerIdx], gDist, closestDist, myE, maxEnemyE, othersNow, gEffP, bestCorridorDensity, bestCorridorMaxE);
        }

        // Record live Area-Targeting cluster centroid & density for onPaint()!
        double cWx = cloudCx[bestOwnerIdx], cWy = cloudCy[bestOwnerIdx], cWsum = 1.0;
        for (int j = 0; j < evalCount; j++) {
            if (j == bestOwnerIdx) continue;
            double dSq = Point2D.distanceSq(cloudCx[bestOwnerIdx], cloudCy[bestOwnerIdx], cloudCx[j], cloudCy[j]);
            if (dSq < 120000.0) {
                double w = Math.exp(-dSq / (2.0 * 215.0 * 215.0));
                cWx += cloudCx[j] * w;
                cWy += cloudCy[j] * w;
                cWsum += w;
            }
        }
        debugClusterX = cWx / cWsum;
        debugClusterY = cWy / cWsum;
        debugClusterDensity = bestCorridorDensity + 0.5 * bestSpatialDensity;

        double bulletDamage = 4.0 * bulletPower + (bulletPower > 1.0 ? 2.0 * (bulletPower - 1.0) : 0.0);
        EnemyState chosen = evalEnemies[bestOwnerIdx];
        primaryTargetName = chosen.name;

        // Populate debug HUD & visuals
        debugTargetPos = new Point2D.Double(evalTx[bestOwnerIdx], evalTy[bestOwnerIdx]);
        System.arraycopy(evalFeats[bestOwnerIdx], 0, debugLastGunFeatures, 0, NUM_FEATURES);
        System.arraycopy(evalNNProbs[bestOwnerIdx], 0, debugLastGunProbs, 0, NUM_BINS);
        debugLastMeaFwd = evalMeaFwd[bestOwnerIdx];
        debugLastMeaRev = evalMeaRev[bestOwnerIdx];
        debugActiveGunName = (debugClusterDensity >= 0.65) ? "AREA-PIF+NN" : "L2-PIF+NN";
        debugLastAimAngle = bestAngle;
        debugLastPower = bulletPower;

        double gunTurn = Utils.normalRelativeAngle(bestAngle - gunH);
        setTurnGunRightRadians(gunTurn);

        // Continuous high-ROI firing: NEVER leave gun idle (keeps DPS high & casts shadows), only hold at critical HP!
        double chosenDist = Point2D.distance(nextMyX, nextMyY, evalTx[bestOwnerIdx], evalTy[bestOwnerIdx]);
        boolean isKillShot = chosen.energy <= bulletDamage + 0.5 && chosenDist < 620.0;
        boolean energyHold = !isKillShot && myE < 8.0 && othersNow >= 2 && chosenDist > 260.0;
        if (oneTickBeforeReady && !energyHold && Math.abs(gunTurn) <= Rules.GUN_TURN_RATE_RADIANS + 0.035) {
            hasMeleeLock = true;
            meleeLockTime = time;
            meleeLockAngle = bestAngle;
            meleeLockPower = bulletPower;
            meleeLockTargetName = chosen.name;
        }

        double tightFireTol = Math.max(0.036, Math.atan(18.0 / Math.max(38.0, chosenDist)));
        boolean shouldFire = getGunHeat() == 0.0
                && !energyHold
                && Math.abs(gunTurn) <= tightFireTol
                && myE > bulletPower + 0.02;

        if (shouldFire) {
            Bullet fired = setFireBullet(bulletPower);
            boolean isReal = (fired != null);
            if (isReal) {
                if (fired != null) {
                    for (EnemyWave ew : enemyWaves) {
                        if (ew.isMeleeWave) castBulletShadowOntoWave(fired, ew, time);
                    }
                }
                EnemyModel cm = enemyModels.computeIfAbsent(chosen.name, EnemyModel::new);
                cm.meleeShots++;
                cm.meleeRecentShots = cm.meleeRecentShots * 0.94 + 1.0;
                cm.meleeRecentHits = cm.meleeRecentHits * 0.94;
            }
            GunPrediction dummyPred = new GunPrediction();
            dummyPred.gunGFs = new double[EnemyModel.NUM_GUNS];
            spawnGunWave(
                    chosen, fired, nextMyX, nextMyY, evalTx[bestOwnerIdx], evalTy[bestOwnerIdx],
                    bulletPower, evalMeaFwd[bestOwnerIdx], evalMeaRev[bestOwnerIdx],
                    evalFeats[bestOwnerIdx], dummyPred, isReal, true, time
            );
        } else if (time % 3 == 0) {
            GunPrediction dummyPred = new GunPrediction();
            dummyPred.gunGFs = new double[EnemyModel.NUM_GUNS];
            for (int i = 0; i < Math.min(evalCount, 3); i++) {
                if ((time - evalEnemies[i].lastScanTime) <= 3) {
                    spawnGunWave(
                            evalEnemies[i], null, nextMyX, nextMyY, evalTx[i], evalTy[i],
                            bulletPower, evalMeaFwd[i], evalMeaRev[i],
                            evalFeats[i], dummyPred, false, true, time
                    );
                }
            }
        }
    }

    /** High-ROI + Dual-Layer Area-Targeting Melee Power: 1480/effDist + cluster boosts + balanced 3-bot power! */
    private double computeMeleeTargetPower(EnemyState target, double dist, double closestDist, double myE, double maxEnemyE, int othersNow, double effHitP, double areaDensity, double corridorMaxE) {
        double effTargetE = (areaDensity >= 0.45) ? Math.max(target.energy, corridorMaxE) : target.energy;
        double killP = (effTargetE <= 0.0) ? 0.1
                : ((effTargetE <= 4.0) ? (effTargetE / 4.0) : ((effTargetE + 2.0) / 6.0));
        double effDist = Math.min(dist, closestDist * 1.25);
        double p = clamp(1480.0 / Math.max(80.0, effDist), 0.1, 2.999);
        if (areaDensity >= 0.45 && myE > 22.0 && dist < 540.0) {
            p = Math.min(2.999, p + 0.40 * Math.min(1.5, areaDensity));
        }
        if (effHitP >= 0.35 && myE > 22.0 && dist < 460.0) {
            p = Math.max(p, 2.999);
        }
        if (dist > 355.0) {
            p = Math.min(p, myE / 12.6);
        }
        // In 3-bot endgame, keep solid punch while conserving slightly if behind in energy!
        if (othersNow == 2 && dist > 380.0 && target.energy > 14.0) {
            p = Math.min(p, (myE < maxEnemyE - 6.0) ? 1.90 : 2.45);
        }
        p = Math.min(p, killP + 0.015);
        p = Math.min(p, Math.min(myE - 0.02, myE / 6.0));
        return clamp(p, 0.1, 2.999);
    }

    /** Exact ray distance from (x, y) along heading `angle` to the inner battlefield wall rectangle (18.5px safe inset). */
    private double rayDistToWall(double x, double y, double angle) {
        final double safeWall = WALL_MARGIN + 0.50;
        double sx = Math.sin(angle);
        double sy = Math.cos(angle);
        double dist = 1200.0;
        if (sx > 1e-6) dist = Math.min(dist, (bfWidth - safeWall - x) / sx);
        else if (sx < -1e-6) dist = Math.min(dist, (safeWall - x) / sx);
        if (sy > 1e-6) dist = Math.min(dist, (bfHeight - safeWall - y) / sy);
        else if (sy < -1e-6) dist = Math.min(dist, (safeWall - y) / sy);
        return Math.max(0.0, dist);
    }

    /**
     * Simulates exact Robocode physics & wall-smoothing for the target orbiting forward (+orbitDir)
     * and reverse (-orbitDir) until bullet interception, returning Precise Wall-Bounded MEA {meaFwd, meaRev}.
     */
    private double[] computePreciseMEABounds(
            double originX, double originY, double tx, double ty,
            double th, double tv, double absBearing, int orbitDir, double bulletSpeed
    ) {
        double naiveMEA = Math.asin(Math.min(1.0, 8.0 / bulletSpeed));
        double meaFwd = simulateEscapeAngle(originX, originY, tx, ty, th, tv, absBearing, orbitDir, bulletSpeed, naiveMEA);
        double meaRev = simulateEscapeAngle(originX, originY, tx, ty, th, tv, absBearing, -orbitDir, bulletSpeed, naiveMEA);
        return new double[]{
                clamp(meaFwd, 0.08, naiveMEA * 1.12),
                clamp(meaRev, 0.08, naiveMEA * 1.12)
        };
    }

    private double simulateEscapeAngle(
            double originX, double originY, double tx, double ty,
            double th, double tv, double absBearing, int dir, double bulletSpeed, double fallbackMEA
    ) {
        SimState s = new SimState(tx, ty, th, tv, 0);
        double maxOffset = 0.0;
        for (int t = 1; t <= 85; t++) {
            double bear = absoluteBearing(originX, originY, s.x, s.y);
            double dist = Point2D.distance(originX, originY, s.x, s.y);
            double desired = wallSmoothing(s.x, s.y, bear + dir * (Math.PI / 2.0), dir, dist);
            stepPhysics(s, desired, 8.0);
            double curDist = Point2D.distance(originX, originY, s.x, s.y);
            double curAng = absoluteBearing(originX, originY, s.x, s.y);
            double signedOff = Utils.normalRelativeAngle(curAng - absBearing) * dir;
            if (signedOff > maxOffset) maxOffset = signedOff;
            if (t * bulletSpeed >= curDist) {
                return Math.max(0.08, maxOffset);
            }
        }
        return fallbackMEA;
    }

    /** Exact iterative circular/linear kinematic predictor (wall-clamped) as Shot-#1 prior & Virtual Gun. */
    private double[] predictCircularDistribution(
            double tx, double ty, double th, double tv, double dH,
            double originX, double originY, double bulletSpeed,
            double absBearing, int orbitDir, double meaFwd, double meaRev
    ) {
        double sx = tx;
        double sy = ty;
        double sh = th;
        double maxX = fieldRect.getMaxX();
        double maxY = fieldRect.getMaxY();

        for (int t = 1; t <= 85; t++) {
            sh = Utils.normalAbsoluteAngle(sh + dH);
            double nx = sx + Math.sin(sh) * tv;
            double ny = sy + Math.cos(sh) * tv;
            if (nx < WALL_MARGIN || nx > maxX || ny < WALL_MARGIN || ny > maxY) {
                sx = clamp(nx, WALL_MARGIN, maxX);
                sy = clamp(ny, WALL_MARGIN, maxY);
                break;
            }
            sx = nx;
            sy = ny;
            if (Point2D.distance(originX, originY, sx, sy) <= t * bulletSpeed) {
                break;
            }
        }

        double predAng = absoluteBearing(originX, originY, sx, sy);
        double offset = Utils.normalRelativeAngle(predAng - absBearing);
        double circGF = offsetToGF(offset, orbitDir, meaFwd, meaRev);

        double[] out = new double[NUM_BINS];
        double sigma = 0.08;
        double invTwoVar = 1.0 / (2.0 * sigma * sigma);
        double sum = 0.0;
        for (int b = 0; b < NUM_BINS; b++) {
            double diff = binToGF(b) - circGF;
            double v = Math.exp(-(diff * diff) * invTwoVar);
            out[b] = v;
            sum += v;
        }
        if (sum > 1e-12) {
            for (int b = 0; b < NUM_BINS; b++) out[b] /= sum;
        }
        return out;
    }

    private double chooseBulletPower(EnemyState target, double dist, EnemyModel model) {
        double myE = getEnergy();
        double enE = target.energy;
        boolean isMelee = getOthers() > 1;
        double hitRate = model.getRollingHitRate();

        // Base power tuned by distance & mode
        double power;
        if (isMelee) {
            if (dist < 200.0) {
                power = 3.0;
            } else if (dist < 400.0) {
                power = 2.65;
            } else if (dist < 580.0) {
                power = 2.15;
            } else {
                power = 1.7;
            }
        } else {
            // Disabled enemy: exact minimum finishing tap
            if (enE <= 0.01) return 0.1;

            if (dist < 130.0) {
                power = 2.99;
            } else {
                // Physics-calibrated Expected-Value 1v1 Bullet Power Optimizer (true Robocode Score-Share objective!)
                double coolingRate = Math.max(0.05, getGunCoolingRate());
                double ep = clamp(model.enemyBulletPower, 0.1, 3.0);
                double eCd = Math.ceil((1.0 + ep / 5.0) / coolingRate);
                // Use smoothed mean enemy hit rate (NOT flattener's Math.max spike!) to prevent 2.99 suicide spirals!
                double eHr = model.getSmoothedEnemyHitRate();
                double eDmgPerHit = 4.0 * ep + (ep > 1.0 ? 2.0 * (ep - 1.0) : 0.0);
                double eDmgRate = eDmgPerHit * eHr / eCd;
                double eGainRate = 3.0 * ep * eHr / eCd;
                double eCostRate = ep / eCd;

                double priorHr = Math.min(0.45, (36.0 / Math.max(80.0, dist)) * 1.4);
                double obsRate = model.getBlendedMyHitRate();
                double obsW = Math.min(model.realShots, 200.0);
                double baseHr = (priorHr * 6.0 + obsRate * obsW) / (6.0 + obsW);
                double avgSpeed = (model.myBulletSpeedWeight > 0.5)
                        ? (model.myBulletSpeedSum / model.myBulletSpeedWeight) : 14.15;
                double speedExp = (model.realShots >= 18 && obsRate < 0.18) ? 1.45 : 1.25;
                double maxAllowedP = (dist > 220.0 && model.realShots >= 14 && obsRate < 0.18) ? 1.99 : 2.99;

                // Full 16-point candidate grid (0.10..2.99) maximizing true Robocode score share (never rewards self-bleed!)
                double[] candPowers = {0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.49, 0.60, 0.75, 0.95, 1.20, 1.49, 1.99, 2.49, 2.99};
                double bestP = 0.85;
                double bestScore = Double.NEGATIVE_INFINITY;
                for (double p : candPowers) {
                    if (p > myE - 0.05 || p > maxAllowedP) continue;
                    double cd = Math.ceil((1.0 + p / 5.0) / coolingRate);
                    double speedRatio = (20.0 - 3.0 * p) / Math.max(1.0, avgSpeed);
                    double hr = clamp(baseHr * Math.pow(speedRatio, speedExp), 0.02, 0.95);
                    double pDmg = 4.0 * p + (p > 1.0 ? 2.0 * (p - 1.0) : 0.0);
                    double dmgRate = pDmg * hr / cd;
                    double gainRate = 3.0 * p * hr / cd;
                    double costRate = p / cd;

                    double myLossPerTick = Math.max(1e-4, eDmgRate + costRate - gainRate);
                    double enLossPerTick = Math.max(1e-4, dmgRate + eCostRate - eGainRate);
                    double tMy = myE / myLossPerTick;
                    double tEn = Math.max(0.1, enE) / enLossPerTick;
                    double ticksLeft = Math.min(tMy, tEn);
                    double winMargin = clamp((tMy - tEn) / Math.max(1.0, ticksLeft), -2.0, 2.0);
                    double margin = (myE - myLossPerTick * ticksLeft) - (enE - enLossPerTick * ticksLeft);
                    double var = (ticksLeft / cd) * hr * (1.0 - hr) * (pDmg + 3.0 * p) * (pDmg + 3.0 * p)
                            + (ticksLeft / eCd) * eHr * (1.0 - eHr) * (eDmgPerHit + 3.0 * ep) * (eDmgPerHit + 3.0 * ep);
                    double z = clamp(margin / Math.max(1.0, Math.sqrt(var)), -15.0, 15.0);
                    double winProb = 1.0 / (1.0 + Math.exp(-1.702 * z));

                    double myTotalDmg = roundMyDmg + dmgRate * ticksLeft;
                    double enTotalDmg = roundEnemyDmg + eDmgRate * ticksLeft;
                    double myScore = myTotalDmg * (1.0 + 0.2 * winProb) + 60.0 * winProb;
                    double enScore = enTotalDmg * (1.0 + 0.2 * (1.0 - winProb)) + 60.0 * (1.0 - winProb);
                    double ev = (myScore - enScore) + 120.0 * winProb + 35.0 * winMargin;
                    if (ev > bestScore) {
                        bestScore = ev;
                        bestP = p;
                    }
                }
                // Energy-guarded bullet power floor: strong firepower above 20 HP, 0.10-0.49 laser survival below 20 HP
                if (myE > 20.0) {
                    double floorP;
                    if (dist <= 170.0) {
                        floorP = 2.20;
                    } else if (dist <= 380.0) {
                        floorP = 1.05;
                    } else {
                        floorP = (myE > enE + 12.0) ? 0.95 : 0.85;
                    }
                    if (myE < 30.0) {
                        floorP = Math.min(floorP, Math.max(0.60, (myE - 10.0) / 18.0));
                    }
                    bestP = Math.max(bestP, floorP);
                }
                power = bestP;
            }
        }

        // Exact kill-shot power (don't waste energy overkilling)
        double killPower = (enE <= 4.0) ? (enE / 4.0 + 0.005) : ((enE + 2.0) / 6.0 + 0.005);
        power = Math.min(power, killPower);

        // Melee energy preservation when low on energy (1v1 already uses exact 0.10..0.49 survival optimizer!)
        if (isMelee && myE < 22.0) {
            power = Math.min(power, Math.max(0.2, myE / 10.0));
        }

        return clamp(power, 0.1, 3.0);
    }

    private static double pickOptimalGF(
            double[] probs, double halfBotGF,
            double originX, double originY, double dist,
            double absBearing, int orbitDir, double meaFwd, double meaRev,
            Rectangle2D.Double fieldRect
    ) {
        double[] windowScore = new double[NUM_BINS];
        boolean[] valid = new boolean[NUM_BINS];
        int bestIdx = MID_BIN;
        double bestScore = -1.0;

        // Integrate probability mass over the exact angular bot width at each bin
        double winRadius = Math.max(halfBotGF * 1.0, 0.045);
        for (int i = 0; i < NUM_BINS; i++) {
            double centerGF = binToGF(i);
            double testAng = gfToAngle(absBearing, orbitDir, centerGF, meaFwd, meaRev);
            double px = originX + Math.sin(testAng) * dist;
            double py = originY + Math.cos(testAng) * dist;
            if (!fieldRect.contains(px, py)) continue;
            valid[i] = true;

            double score = 0.0;
            for (int j = 0; j < NUM_BINS; j++) {
                double diff = Math.abs(binToGF(j) - centerGF);
                if (diff <= winRadius) {
                    double w = 1.0 - 0.50 * (diff / (winRadius + 1e-5));
                    score += probs[j] * w;
                }
            }
            windowScore[i] = score;
            if (score > bestScore) {
                bestScore = score;
                bestIdx = i;
            }
        }

        // Sub-bin parabolic interpolation for continuous aim precision
        double bestGF = binToGF(bestIdx);
        if (bestIdx > 0 && bestIdx < NUM_BINS - 1 && valid[bestIdx - 1] && valid[bestIdx + 1]) {
            double yL = windowScore[bestIdx - 1];
            double yC = windowScore[bestIdx];
            double yR = windowScore[bestIdx + 1];
            double denom = (yL - 2.0 * yC + yR);
            if (denom < -1e-9) {
                double delta = clamp(0.5 * (yL - yR) / denom, -0.5, 0.5);
                double binStep = 2.0 / (NUM_BINS - 1);
                bestGF = clamp(bestGF + delta * binStep, -1.0, 1.0);
            }
        }
        return bestGF;
    }

    private void spawnGunWave(
            EnemyState target, Bullet bullet, double originX, double originY, double tx, double ty,
            double bulletPower, double meaFwd, double meaRev, double[] features,
            GunPrediction pred, boolean isReal, boolean isMelee, long time
    ) {
        double bulletSpeed = 20.0 - 3.0 * bulletPower;
        GunWave gw = new GunWave();
        gw.targetName = target.name;
        gw.bullet = bullet;
        gw.fireX = originX;
        gw.fireY = originY;
        gw.targetInitX = tx;
        gw.targetInitY = ty;
        gw.spawnTick = time;
        gw.fireTime = time;
        gw.originLocked = false;
        gw.bulletPower = bulletPower;
        gw.bulletSpeed = bulletSpeed;
        gw.directAngle = absoluteBearing(originX, originY, tx, ty);
        gw.orbitDir = (target.lastOrbitDir != 0) ? target.lastOrbitDir : 1;
        gw.meaFwd = meaFwd;
        gw.meaRev = meaRev;
        gw.features = features;
        gw.isReal = isReal;
        gw.isMelee = isMelee;
        gw.virtuality = isReal ? 0.0 : clamp((time - lastRealShotTime) / 5.0, 0.0, 1.0);
        gw.gunGFs = pred.gunGFs;
        gunWaves.add(gw);
    }

    private void updateGunWaves(long time) {
        double myX = getX();
        double myY = getY();
        Iterator<GunWave> it = gunWaves.iterator();
        while (it.hasNext()) {
            GunWave gw = it.next();

            // On tick T+1, lock the EXACT bullet launch origin & recompute directAngle with zero parallax!
            if (!gw.originLocked && time == gw.spawnTick + 1) {
                if (gw.bullet != null && gw.bullet.isActive()) {
                    double bh = gw.bullet.getHeadingRadians();
                    gw.fireX = gw.bullet.getX() - Math.sin(bh) * gw.bulletSpeed;
                    gw.fireY = gw.bullet.getY() - Math.cos(bh) * gw.bulletSpeed;
                    gw.fireTime = time - 1;
                    for (EnemyWave ew : enemyWaves) {
                        castBulletShadowOntoWave(gw.bullet, ew, time);
                    }
                } else {
                    gw.fireX = myX;
                    gw.fireY = myY;
                    gw.fireTime = time - 1;
                }
                gw.directAngle = absoluteBearing(gw.fireX, gw.fireY, gw.targetInitX, gw.targetInitY);
                gw.originLocked = true;
            }

            EnemyState st = enemies.get(gw.targetName);
            if (st == null || !st.alive) {
                it.remove();
                continue;
            }

            double prevTraveled = (time - 1 - gw.fireTime) * gw.bulletSpeed;
            double currTraveled = (time - gw.fireTime) * gw.bulletSpeed;

            double[] cx = {st.x - 18.0, st.x + 18.0, st.x - 18.0, st.x + 18.0};
            double[] cy = {st.y - 18.0, st.y - 18.0, st.y + 18.0, st.y + 18.0};
            double minCornerD = Double.POSITIVE_INFINITY;
            double maxCornerD = -1.0;
            for (int c = 0; c < 4; c++) {
                double cd = Point2D.distance(gw.fireX, gw.fireY, cx[c], cy[c]);
                if (cd < minCornerD) minCornerD = cd;
                if (cd > maxCornerD) maxCornerD = cd;
            }

            // Exact 4-edge 36x36 box-annulus intersection for pixel-exact Sweep-Line GunWave intervals!
            if (currTraveled >= minCornerD && prevTraveled <= maxCornerD) {
                double[] boxOff = new double[]{Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY};
                if (updateBoxWaveInterval(st.x, st.y, gw.fireX, gw.fireY, prevTraveled, currTraveled, gw.directAngle, boxOff)) {
                    double gf1 = offsetToGF(boxOff[0], gw.orbitDir, gw.meaFwd, gw.meaRev);
                    double gf2 = offsetToGF(boxOff[1], gw.orbitDir, gw.meaFwd, gw.meaRev);
                    double lo = Math.min(gf1, gf2);
                    double hi = Math.max(gf1, gf2);
                    if (lo < gw.hitMinGF) gw.hitMinGF = lo;
                    if (hi > gw.hitMaxGF) gw.hitMaxGF = hi;
                    gw.hasIntersected = true;
                }
            }

            if (prevTraveled > maxCornerD) {
                double hitMinGF, hitMaxGF;
                if (gw.hasIntersected && gw.hitMaxGF >= gw.hitMinGF) {
                    hitMinGF = gw.hitMinGF;
                    hitMaxGF = gw.hitMaxGF;
                } else {
                    double angle = absoluteBearing(gw.fireX, gw.fireY, st.x, st.y);
                    double distC = Point2D.distance(gw.fireX, gw.fireY, st.x, st.y);
                    double halfW = Math.atan(18.0 / Math.max(36.0, distC));
                    double gf1 = offsetToGF(Utils.normalRelativeAngle(angle - halfW - gw.directAngle), gw.orbitDir, gw.meaFwd, gw.meaRev);
                    double gf2 = offsetToGF(Utils.normalRelativeAngle(angle + halfW - gw.directAngle), gw.orbitDir, gw.meaFwd, gw.meaRev);
                    hitMinGF = Math.min(gf1, gf2);
                    hitMaxGF = Math.max(gf1, gf2);
                }

                EnemyModel model = enemyModels.get(gw.targetName);
                if (model != null) {
                    model.trainGunWave(gw, hitMinGF, hitMaxGF);
                }
                if (gw.isMelee && globalMeleeNN != null) {
                    double hitCenter = 0.5 * (hitMinGF + hitMaxGF);
                    double hitHalf = Math.max(0.035, 0.5 * (hitMaxGF - hitMinGF));
                    globalMeleeNN.trainSample(gw.features, hitCenter, hitHalf, gw.isReal ? 1.4 : 0.6, gw.isReal ? 5 : 2);
                }
                it.remove();
            }
        }
    }

    // =========================================================================
    // PHYSICS SIMULATION & WALL SMOOTHING
    // =========================================================================
    private void stepPhysics(SimState s, double desiredAngle, double desiredMaxSpeed) {
        double angleDiff = Utils.normalRelativeAngle(desiredAngle - s.heading);
        double dir = 1.0;
        if (Math.abs(angleDiff) > Math.PI / 2.0) {
            angleDiff = Utils.normalRelativeAngle(angleDiff + Math.PI);
            dir = -1.0;
        }

        double maxTurn = Math.toRadians(10.0 - 0.75 * Math.abs(s.velocity));
        s.heading = Utils.normalAbsoluteAngle(s.heading + clamp(angleDiff, -maxTurn, maxTurn));

        double targetVel = desiredMaxSpeed * dir;
        if (targetVel == 0.0) {
            if (s.velocity > 0) s.velocity = Math.max(0.0, s.velocity - 2.0);
            else s.velocity = Math.min(0.0, s.velocity + 2.0);
        } else if (s.velocity * targetVel < 0) {
            // Decelerating through zero
            double decel = 2.0 * Math.signum(targetVel);
            if (Math.abs(s.velocity) <= 2.0) {
                s.velocity = Math.signum(targetVel) * (1.0 - Math.abs(s.velocity) / 2.0);
            } else {
                s.velocity += decel;
            }
        } else if (Math.abs(targetVel) > Math.abs(s.velocity)) {
            s.velocity += Math.signum(targetVel) * Math.min(1.0, Math.abs(targetVel - s.velocity));
        } else {
            s.velocity -= Math.signum(s.velocity) * Math.min(2.0, Math.abs(s.velocity - targetVel));
        }
        s.velocity = clamp(s.velocity, -8.0, 8.0);

        s.x = clamp(s.x + Math.sin(s.heading) * s.velocity, WALL_MARGIN, bfWidth - WALL_MARGIN);
        s.y = clamp(s.y + Math.cos(s.heading) * s.velocity, WALL_MARGIN, bfHeight - WALL_MARGIN);
        s.time++;
    }

    private double wallSmoothing(double x, double y, double startAngle, int orientation, double distToEnemy) {
        double stick = clamp(distToEnemy * 0.42, 115.0, WALL_STICK);
        double angle = startAngle;
        int iter = 0;
        while (!fieldRect.contains(
                x + Math.sin(angle) * stick,
                y + Math.cos(angle) * stick
        ) && iter < 70) {
            angle += orientation * 0.04;
            iter++;
        }
        return angle;
    }

    private void setBackAsFront(double goAngle, double maxSpeed) {
        double angle = Utils.normalRelativeAngle(goAngle - getHeadingRadians());
        double dir = 1.0;
        if (Math.abs(angle) > Math.PI / 2.0) {
            angle = Utils.normalRelativeAngle(angle + Math.PI);
            dir = -1.0;
        }
        plannedTurnRad = angle;
        plannedMaxVel = maxSpeed;
        plannedMoveDir = (maxSpeed <= 0.01) ? 0.0 : dir;
        setTurnRightRadians(angle);
        setMaxVelocity(maxSpeed);
        if (maxSpeed <= 0.01) {
            setAhead(0);
        } else {
            setAhead(100.0 * dir);
        }
    }

    /** Exact 1-tick Robocode physics prediction of our own next position using plannedTurnRad & plannedMaxVel! */
    private void predictNextSelfPos() {
        double h = getHeadingRadians();
        double v = getVelocity();
        double maxTurn = Math.toRadians(10.0 - 0.75 * Math.abs(v));
        h = Utils.normalAbsoluteAngle(h + clamp(plannedTurnRad, -maxTurn, maxTurn));
        double targetVel = plannedMaxVel * plannedMoveDir;
        if (targetVel == 0.0) {
            v = (v > 0.0) ? Math.max(0.0, v - 2.0) : Math.min(0.0, v + 2.0);
        } else if (v * targetVel < 0.0) {
            if (Math.abs(v) <= 2.0) {
                v = Math.signum(targetVel) * (1.0 - Math.abs(v) / 2.0);
            } else {
                v += 2.0 * Math.signum(targetVel);
            }
        } else if (Math.abs(targetVel) > Math.abs(v)) {
            v += Math.signum(targetVel) * Math.min(1.0, Math.abs(targetVel - v));
        } else {
            v -= Math.signum(v) * Math.min(2.0, Math.abs(v - targetVel));
        }
        v = clamp(v, -8.0, 8.0);
        myNextX = clamp(getX() + Math.sin(h) * v, WALL_MARGIN, bfWidth - WALL_MARGIN);
        myNextY = clamp(getY() + Math.cos(h) * v, WALL_MARGIN, bfHeight - WALL_MARGIN);
    }

    // =========================================================================
    // DEBUG GRAPHICS (onPaint)
    // =========================================================================
    @Override
    public void onPaint(Graphics2D g) {
        if (useDuelMode && activeDuel != null) {
            activeDuel.paint(g, this);
            return;
        }
        long time = getTime();

        // 1) Draw incoming Enemy Waves with live Neural Network Danger Heatmap Arcs
        for (EnemyWave w : enemyWaves) {
            double r = (time - w.fireTime) * w.bulletSpeed;
            if (r < 5 || r > 1500) continue;

            // Subtle base wave ring
            g.setColor(new Color(120, 180, 255, 55));
            g.setStroke(new BasicStroke(1.0f));
            g.draw(new Ellipse2D.Double(w.fireX - r, w.fireY - r, 2 * r, 2 * r));

            // Danger heatmap along the escape cone [-1, +1] GF
            double maxD = 1e-6;
            for (double d : w.dangerBins) if (d > maxD) maxD = d;

            double stepAngle = (2.0 * w.maxEscapeAngle) / NUM_BINS;
            g.setStroke(new BasicStroke(3.2f));
            for (int b = 0; b < NUM_BINS; b++) {
                double gf = binToGF(b);
                double norm = clamp(w.dangerBins[b] / maxD, 0.0, 1.0);
                // Green (safe) -> Yellow -> Red (high danger)
                int red = (int) (255 * Math.min(1.0, norm * 2.0));
                int green = (int) (255 * Math.min(1.0, (1.0 - norm) * 2.0));
                g.setColor(new Color(red, green, 50, 185));

                double centerRad = w.directAngle + w.orbitDir * gf * w.maxEscapeAngle;
                double a1 = centerRad - stepAngle * 0.5;
                double a2 = centerRad + stepAngle * 0.5;
                double x1 = w.fireX + Math.sin(a1) * r;
                double y1 = w.fireY + Math.cos(a1) * r;
                double x2 = w.fireX + Math.sin(a2) * r;
                double y2 = w.fireY + Math.cos(a2) * r;
                g.draw(new Line2D.Double(x1, y1, x2, y2));
            }
        }

        // 2) Draw 1v1 Simulated Surfing Paths (CW / CCW / Stop / Chosen GoTo Pocket)
        if (getOthers() <= 1) {
            drawSurfPath(g, debugPathCCW, debugChosenBranch == -1 ? new Color(0, 255, 180, 230) : new Color(255, 160, 60, 100), debugChosenBranch == -1 ? 2.5f : 1.1f);
            drawSurfPath(g, debugPathCW, debugChosenBranch == 1 ? new Color(0, 255, 180, 230) : new Color(255, 160, 60, 100), debugChosenBranch == 1 ? 2.5f : 1.1f);
            drawSurfPath(g, debugPathStop, debugChosenBranch == 0 ? new Color(0, 255, 180, 230) : new Color(200, 200, 255, 100), debugChosenBranch == 0 ? 2.5f : 1.1f);
            if (debugChosenBranch == 2 && !debugPathBest.isEmpty()) {
                drawSurfPath(g, debugPathBest, new Color(0, 255, 220, 240), 2.8f);
            }
        }

        // 3) Draw Melee MRM Candidate Risk Field & Destination
        if (getOthers() > 1 && !lastMrmCandidates.isEmpty()) {
            double minR = Double.POSITIVE_INFINITY, maxR = -Double.POSITIVE_INFINITY;
            for (MrmPoint p : lastMrmCandidates) {
                if (p.risk < minR) minR = p.risk;
                if (p.risk > maxR) maxR = p.risk;
            }
            double span = Math.max(1e-6, maxR - minR);
            for (MrmPoint p : lastMrmCandidates) {
                double n = clamp((p.risk - minR) / span, 0.0, 1.0);
                int red = (int) (255 * n);
                int green = (int) (255 * (1.0 - n));
                g.setColor(new Color(red, green, 70, 175));
                g.fill(new Ellipse2D.Double(p.x - 4, p.y - 4, 8, 8));
            }
            if (mrmTarget != null) {
                g.setColor(new Color(0, 255, 220, 210));
                g.setStroke(new BasicStroke(2.0f));
                g.draw(new Line2D.Double(getX(), getY(), mrmTarget.x, mrmTarget.y));
                g.draw(new Ellipse2D.Double(mrmTarget.x - 10, mrmTarget.y - 10, 20, 20));
            }
            if (!debugPathBest.isEmpty()) {
                drawSurfPath(g, debugPathBest, new Color(0, 255, 200, 230), 2.4f);
            }
            // Draw live Melee 2D DC-PIF + Neural Network predicted intercept point cloud!
            for (double[] pt : debugMeleePifPoints) {
                int alpha = (int) (80 + 165 * pt[2]);
                g.setColor(new Color(255, (int) (220 - 150 * pt[2]), 255, alpha));
                g.fill(new Ellipse2D.Double(pt[0] - 2.5, pt[1] - 2.5, 5.0, 5.0));
            }
            // Draw live Area-Targeting Cluster Density Halo & Collateral Firing Corridor!
            if (debugClusterDensity >= 0.45) {
                double cRad = 90.0 + Math.min(90.0, debugClusterDensity * 35.0);
                int cAlpha = (int) clamp(55 + debugClusterDensity * 45, 55, 160);
                g.setColor(new Color(255, 195, 40, cAlpha / 2));
                g.fill(new Ellipse2D.Double(debugClusterX - cRad, debugClusterY - cRad, 2 * cRad, 2 * cRad));
                g.setColor(new Color(255, 210, 60, cAlpha));
                g.setStroke(new BasicStroke(1.8f));
                g.draw(new Ellipse2D.Double(debugClusterX - cRad, debugClusterY - cRad, 2 * cRad, 2 * cRad));
            }
        }

        // 4) Draw Gun Waves, Predicted Neural Network GF Histogram & Aim Vector
        if (debugTargetPos != null && primaryTargetName != null) {
            EnemyState tgt = enemies.get(primaryTargetName);
            if (tgt != null && tgt.alive) {
                // Aim line
                double dist = Point2D.distance(getX(), getY(), tgt.x, tgt.y);
                double ax = getX() + Math.sin(debugLastAimAngle) * dist;
                double ay = getY() + Math.cos(debugLastAimAngle) * dist;
                g.setColor(new Color(0, 240, 255, 180));
                g.setStroke(new BasicStroke(1.6f));
                g.draw(new Line2D.Double(getX(), getY(), ax, ay));
                g.fill(new Ellipse2D.Double(ax - 5, ay - 5, 10, 10));

                // Projected Neural Network GuessFactor probability spikes around target (using PreciseMEA)
                double absBearing = absoluteBearing(getX(), getY(), tgt.x, tgt.y);
                int orbitDir = (tgt.lastOrbitDir != 0) ? tgt.lastOrbitDir : 1;

                double maxP = 1e-6;
                for (double p : debugLastGunProbs) if (p > maxP) maxP = p;

                g.setStroke(new BasicStroke(2.2f));
                for (int b = 0; b < NUM_BINS; b++) {
                    double norm = clamp(debugLastGunProbs[b] / maxP, 0.0, 1.0);
                    double ang = gfToAngle(absBearing, orbitDir, binToGF(b), debugLastMeaFwd, debugLastMeaRev);
                    double innerR = dist;
                    double outerR = dist + 6.0 + norm * 42.0;
                    double x1 = getX() + Math.sin(ang) * innerR;
                    double y1 = getY() + Math.cos(ang) * innerR;
                    double x2 = getX() + Math.sin(ang) * outerR;
                    double y2 = getY() + Math.cos(ang) * outerR;
                    g.setColor(new Color((int) (255 * norm), (int) (120 + 135 * (1 - norm)), 255, 190));
                    g.draw(new Line2D.Double(x1, y1, x2, y2));
                }

                // Target reticle
                g.setColor(new Color(255, 70, 150, 200));
                g.setStroke(new BasicStroke(1.5f));
                g.draw(new Rectangle2D.Double(tgt.x - 20, tgt.y - 20, 40, 40));
            }
        }

        // Draw real airborne Gun Waves
        g.setStroke(new BasicStroke(1.0f));
        for (GunWave gw : gunWaves) {
            if (!gw.isReal) continue;
            double r = (time - gw.fireTime) * gw.bulletSpeed;
            g.setColor(new Color(0, 255, 190, 60));
            g.draw(new Ellipse2D.Double(gw.fireX - r, gw.fireY - r, 2 * r, 2 * r));
        }

        // 5) Draw Compact AI Telemetry HUD (Bottom-Left)
        drawTelemetryHUD(g);
    }

    private void drawSurfPath(Graphics2D g, List<Point2D.Double> pts, Color color, float stroke) {
        if (pts == null || pts.size() < 2) return;
        g.setColor(color);
        g.setStroke(new BasicStroke(stroke));
        for (int i = 1; i < pts.size(); i++) {
            Point2D.Double p1 = pts.get(i - 1);
            Point2D.Double p2 = pts.get(i);
            g.draw(new Line2D.Double(p1.x, p1.y, p2.x, p2.y));
        }
        Point2D.Double end = pts.get(pts.size() - 1);
        g.fill(new Ellipse2D.Double(end.x - 3.5, end.y - 3.5, 7, 7));
    }

    private void drawTelemetryHUD(Graphics2D g) {
        int x = 12;
        int y = 12;
        int w = 265;
        int h = 112;

        g.setColor(new Color(10, 14, 28, 175));
        g.fillRoundRect(x, y, w, h, 8, 8);
        g.setColor(new Color(0, 210, 255, 180));
        g.setStroke(new BasicStroke(1.2f));
        g.drawRoundRect(x, y, w, h, 8, 8);

        g.setFont(new Font("Monospaced", Font.BOLD, 11));
        String mode = (getOthers() > 1) ? "MELEE MRM + NN" : "1v1 TRUE SURF + NN";
        g.setColor(new Color(0, 255, 200));
        g.drawString("NeuroVortex | " + mode, x + 8, y + h - 14);

        g.setFont(new Font("Monospaced", Font.PLAIN, 10));
        EnemyModel m = (primaryTargetName != null) ? enemyModels.get(primaryTargetName) : null;
        if (m != null) {
            g.setColor(Color.WHITE);
            String line2 = String.format(
                    "Gun:%s  Hit:%.1f%%  Pwr:%.2f",
                    debugActiveGunName, m.getRollingHitRate() * 100.0, debugLastPower
            );
            String line3 = String.format(
                    "NN Train:%d  Loss:%.2f  SurfHits:%d",
                    m.mainGunNN.trainSteps, m.mainGunNN.emaLoss, m.surfHits
            );
            String line4 = String.format(
                    "Dist:%.0f  W:%.2f/%.2f  DirT:%.2f",
                    debugLastGunFeatures[0] * 1000.0,
                    debugLastGunFeatures[7], debugLastGunFeatures[8],
                    debugLastGunFeatures[11]
            );
            String line5 = String.format(
                    "d5:%.0f  d10:%.0f  d20:%.0f  d40:%.0f",
                    debugLastGunFeatures[12] * 40.0,
                    debugLastGunFeatures[13] * 80.0,
                    debugLastGunFeatures[14] * 160.0,
                    debugLastGunFeatures[15] * 320.0
            );
            g.drawString(line2, x + 8, y + h - 30);
            g.setColor(new Color(160, 220, 255));
            g.drawString(line3, x + 8, y + h - 46);
            g.setColor(new Color(220, 235, 255));
            g.drawString(line4, x + 8, y + h - 62);
            g.drawString(line5, x + 8, y + h - 78);

            // Mini 23-feature activation sparkbar
            int barX = x + 8;
            int barY = y + 8;
            int barW = 10;
            for (int i = 0; i < NUM_FEATURES; i++) {
                double val = clamp(Math.abs(debugLastGunFeatures[i]), 0.0, 1.0);
                int bh = (int) (val * 16.0);
                g.setColor(new Color(0, (int) (140 + 115 * val), 255, 200));
                g.fillRect(barX + i * (barW + 2), barY, barW, Math.max(2, bh));
            }
        } else {
            g.setColor(Color.LIGHT_GRAY);
            g.drawString("Scanning battlefield...", x + 8, y + h - 40);
        }
    }

    // =========================================================================
    // MODERN FOUNDATION-MODEL NEURAL BACKBONE (23 -> 36 -> 24 -> 47 SOFTMAX):
    // Online Z-Norm + SiLU + Pre-RMSNorm + SwiGLU Gated Residual Block +
    // Decoupled AdamW w/ Warmup + Prioritized Experience Replay (PER)
    // =========================================================================
    private static final class ResidualMLP {
        private final int inDim;
        private final int h1Dim;
        private final int h2Dim;
        private final int outDim;

        // Online feature standardization (EMA mean & variance)
        private final double[] featMean;
        private final double[] featVar;
        private final double[] xNorm;
        private int featCount = 0;

        // Layer 1 (in -> h1, SiLU), RMSNorm1 (gamma), SwiGLU Layer 2 (gate + value, h1 -> h2), Output (h2 -> out)
        private final double[][] w1, wg, wv, w3;
        private final double[] b1, rmsG1, bg, bv, b3;

        // AdamW first (m) and second (v) moment estimates
        private final double[][] mw1, mwg, mwv, mw3;
        private final double[][] vw1, vwg, vwv, vw3;
        private final double[] mb1, mRmsG1, mbg, mbv, mb3;
        private final double[] vb1, vRmsG1, vbg, vbv, vb3;

        // Mini-batch gradient accumulators
        private final double[][] gw1, gwg, gwv, gw3;
        private final double[] gb1, gRmsG1, gbg, gbv, gb3;

        // Forward/backward scratchpads (zero-allocation per pass!)
        private final double[] z1, s1, a1, n1, zg, sg, siluG, zv, a2, logits, probs;
        private final double[] dLogits, dA2, dN1, dA1;
        private double lastInvRms = 1.0;

        // Prioritized Experience Replay (PER) Ring Buffer
        private static final int REPLAY_CAP = 320;
        private final double[][] replayX = new double[REPLAY_CAP][];
        private final double[] replayGF = new double[REPLAY_CAP];
        private final double[] replayHalfW = new double[REPLAY_CAP];
        private final double[] replayWeight = new double[REPLAY_CAP];
        private final double[] replayPrio = new double[REPLAY_CAP];
        private int replayCount = 0;
        private int replayHead = 0;

        private final double learningRate;
        private final double beta1;
        private final double beta2;
        private final double weightDecay;
        private final double logOutDim;
        private final Random rng;

        private long adamStep = 0;
        private double b1Pow = 1.0;
        private double b2Pow = 1.0;

        int trainSteps = 0;
        double emaLoss;
        double lastConfidence = 0.0;

        ResidualMLP(int inDim, int h1Dim, int h2Dim, int outDim, double lr, double beta1, double weightDecay, long seed) {
            this.inDim = inDim;
            this.h1Dim = h1Dim;
            this.h2Dim = h2Dim;
            this.outDim = outDim;
            this.learningRate = lr;
            this.beta1 = beta1;
            this.beta2 = 0.99;
            this.weightDecay = weightDecay;
            this.logOutDim = Math.log(outDim);
            this.emaLoss = this.logOutDim;
            this.rng = new Random(seed);

            featMean = new double[inDim];
            featVar = new double[inDim];
            Arrays.fill(featVar, 1.0);
            xNorm = new double[inDim];

            w1 = new double[h1Dim][inDim];
            b1 = new double[h1Dim];
            rmsG1 = new double[h1Dim];
            Arrays.fill(rmsG1, 1.0);
            wg = new double[h2Dim][h1Dim];
            bg = new double[h2Dim];
            wv = new double[h2Dim][h1Dim];
            bv = new double[h2Dim];
            w3 = new double[outDim][h2Dim];
            b3 = new double[outDim];

            mw1 = new double[h1Dim][inDim];
            vw1 = new double[h1Dim][inDim];
            mb1 = new double[h1Dim];
            vb1 = new double[h1Dim];
            mRmsG1 = new double[h1Dim];
            vRmsG1 = new double[h1Dim];

            mwg = new double[h2Dim][h1Dim];
            vwg = new double[h2Dim][h1Dim];
            mbg = new double[h2Dim];
            vbg = new double[h2Dim];

            mwv = new double[h2Dim][h1Dim];
            vwv = new double[h2Dim][h1Dim];
            mbv = new double[h2Dim];
            vbv = new double[h2Dim];

            mw3 = new double[outDim][h2Dim];
            vw3 = new double[outDim][h2Dim];
            mb3 = new double[outDim];
            vb3 = new double[outDim];

            gw1 = new double[h1Dim][inDim];
            gb1 = new double[h1Dim];
            gRmsG1 = new double[h1Dim];
            gwg = new double[h2Dim][h1Dim];
            gbg = new double[h2Dim];
            gwv = new double[h2Dim][h1Dim];
            gbv = new double[h2Dim];
            gw3 = new double[outDim][h2Dim];
            gb3 = new double[outDim];

            z1 = new double[h1Dim];
            s1 = new double[h1Dim];
            a1 = new double[h1Dim];
            n1 = new double[h1Dim];
            zg = new double[h2Dim];
            sg = new double[h2Dim];
            siluG = new double[h2Dim];
            zv = new double[h2Dim];
            a2 = new double[h2Dim];
            logits = new double[outDim];
            probs = new double[outDim];
            dLogits = new double[outDim];
            dA2 = new double[h2Dim];
            dN1 = new double[h1Dim];
            dA1 = new double[h1Dim];

            initHe(w1, inDim, 0.70);
            initHe(wg, h1Dim, 0.55);
            initHe(wv, h1Dim, 0.55);
            initHe(w3, h2Dim, 0.50);
        }

        private void initHe(double[][] w, int fanIn, double mult) {
            double scale = Math.sqrt(2.0 / fanIn) * mult;
            for (int i = 0; i < w.length; i++) {
                for (int j = 0; j < w[i].length; j++) {
                    w[i][j] = rng.nextGaussian() * scale;
                }
            }
        }

        private void updateFeatureStats(double[] x) {
            featCount++;
            double alpha = (featCount < 40) ? (1.0 / featCount) : 0.025;
            for (int j = 0; j < inDim; j++) {
                double d = x[j] - featMean[j];
                featMean[j] += alpha * d;
                featVar[j] = (1.0 - alpha) * featVar[j] + alpha * d * d;
            }
        }

        private void normalizeInput(double[] x) {
            if (featCount < 8) {
                for (int j = 0; j < inDim; j++) {
                    xNorm[j] = clamp(x[j], -4.0, 4.0);
                }
            } else {
                for (int j = 0; j < inDim; j++) {
                    double std = Math.sqrt(Math.max(0.04, featVar[j]));
                    xNorm[j] = clamp((x[j] - featMean[j]) / std, -4.0, 4.0);
                }
            }
        }

        /** Forward pass returning a fresh copy of the 47-bin probability distribution and updating lastConfidence. */
        double[] predict(double[] x) {
            forward(x);
            double entropy = 0.0;
            for (int k = 0; k < outDim; k++) {
                double p = probs[k];
                if (p > 1e-9) entropy -= p * Math.log(p);
            }
            double sharpness = clamp(1.0 - entropy / logOutDim, 0.0, 1.0);
            double skill = clamp((logOutDim - emaLoss) / 2.0, 0.0, 1.0);
            lastConfidence = clamp(0.45 * sharpness + 0.55 * Math.sqrt(sharpness * skill), 0.0, 1.0);
            return Arrays.copyOf(probs, outDim);
        }

        private void forward(double[] x) {
            normalizeInput(x);

            // Layer 1: inDim -> h1Dim (SiLU / Swish)
            double sumSq = 0.0;
            for (int i = 0; i < h1Dim; i++) {
                double sum = b1[i];
                double[] row = w1[i];
                for (int j = 0; j < inDim; j++) {
                    sum += row[j] * xNorm[j];
                }
                z1[i] = sum;
                double sig = 1.0 / (1.0 + Math.exp(-clamp(sum, -15.0, 15.0)));
                s1[i] = sig;
                double act = sum * sig;
                a1[i] = act;
                sumSq += act * act;
            }

            // Pre-Norm RMSNorm (LLaMA 3 / Gemma 2 standard)
            double invRms = 1.0 / Math.sqrt(sumSq / h1Dim + 1e-5);
            lastInvRms = invRms;
            for (int i = 0; i < h1Dim; i++) {
                n1[i] = a1[i] * invRms * rmsG1[i];
            }

            // Layer 2: SwiGLU Gated Residual Block (SiLU(Wg * n1) * (Wv * n1) + residual skip)
            for (int i = 0; i < h2Dim; i++) {
                double sgSum = bg[i];
                double svSum = bv[i];
                double[] rg = wg[i];
                double[] rv = wv[i];
                for (int j = 0; j < h1Dim; j++) {
                    double nv = n1[j];
                    sgSum += rg[j] * nv;
                    svSum += rv[j] * nv;
                }
                zg[i] = sgSum;
                double sig = 1.0 / (1.0 + Math.exp(-clamp(sgSum, -15.0, 15.0)));
                sg[i] = sig;
                double gAct = sgSum * sig;
                siluG[i] = gAct;
                zv[i] = svSum;
                a2[i] = gAct * svSum + 0.35 * n1[i];
            }

            // Output Layer: h2Dim -> outDim Softmax
            double maxL = Double.NEGATIVE_INFINITY;
            for (int k = 0; k < outDim; k++) {
                double sum = b3[k];
                double[] row = w3[k];
                for (int j = 0; j < h2Dim; j++) {
                    sum += row[j] * a2[j];
                }
                logits[k] = sum;
                if (sum > maxL) maxL = sum;
            }

            double sumExp = 0.0;
            for (int k = 0; k < outDim; k++) {
                double e = Math.exp(clamp(logits[k] - maxL, -20.0, 20.0));
                probs[k] = e;
                sumExp += e;
            }
            double inv = 1.0 / Math.max(1e-12, sumExp);
            for (int k = 0; k < outDim; k++) {
                probs[k] *= inv;
            }
        }

        /** Adds observation to Prioritized Experience Replay (PER) and performs ONE clean AdamW mini-batch update. */
        void trainSample(double[] x, double targetGF, double halfWidthGF, double weight, int replaySamples) {
            updateFeatureStats(x);
            int curSlot = replayHead;
            replayX[curSlot] = Arrays.copyOf(x, inDim);
            replayGF[curSlot] = targetGF;
            replayHalfW[curSlot] = halfWidthGF;
            replayWeight[curSlot] = weight;
            replayHead = (replayHead + 1) % REPLAY_CAP;
            if (replayCount < REPLAY_CAP) replayCount++;

            zeroGrads();
            double totalWeight = weight;
            double loss = accumulateGrad(x, targetGF, halfWidthGF, weight);
            replayPrio[curSlot] = Math.pow(Math.max(0.05, loss) + 0.15, 0.65);
            emaLoss = 0.94 * emaLoss + 0.06 * loss;
            trainSteps++;

            if (replayCount > 2) {
                int reps = Math.min(replaySamples, replayCount);
                for (int r = 0; r < reps; r++) {
                    int idx;
                    if ((r & 1) == 0 && replayCount >= 6) {
                        // Tournament Prioritized Experience Replay: pick highest surprise-loss among 4 candidates!
                        int bestIdx = rng.nextInt(replayCount);
                        double bestP = replayPrio[bestIdx];
                        for (int t = 0; t < 3; t++) {
                            int cand = rng.nextInt(replayCount);
                            if (replayPrio[cand] > bestP) {
                                bestP = replayPrio[cand];
                                bestIdx = cand;
                            }
                        }
                        idx = bestIdx;
                    } else {
                        // Recency-biased replay to track non-stationary opponent adaptation
                        double u = rng.nextDouble();
                        int age = (int) (u * u * replayCount);
                        idx = (replayHead - 1 - age + REPLAY_CAP * 2) % REPLAY_CAP;
                    }
                    double rw = replayWeight[idx] * 0.7;
                    double rLoss = accumulateGrad(replayX[idx], replayGF[idx], replayHalfW[idx], rw);
                    replayPrio[idx] = Math.pow(Math.max(0.05, rLoss) + 0.15, 0.65);
                    totalWeight += rw;
                }
            }

            applyAdamWStep(1.0 / Math.max(1e-6, totalWeight));
        }

        private void zeroGrads() {
            Arrays.fill(gb1, 0.0);
            Arrays.fill(gRmsG1, 0.0);
            Arrays.fill(gbg, 0.0);
            Arrays.fill(gbv, 0.0);
            Arrays.fill(gb3, 0.0);
            for (int i = 0; i < h1Dim; i++) Arrays.fill(gw1[i], 0.0);
            for (int i = 0; i < h2Dim; i++) {
                Arrays.fill(gwg[i], 0.0);
                Arrays.fill(gwv[i], 0.0);
            }
            for (int i = 0; i < outDim; i++) Arrays.fill(gw3[i], 0.0);
        }

        private double accumulateGrad(double[] x, double targetGF, double halfWidthGF, double sampleWeight) {
            forward(x);

            // Sharp Gaussian soft-label target distribution centered at targetGF
            double sigma = Math.max(0.052, halfWidthGF * 0.88);
            double invTwoVar = 1.0 / (2.0 * sigma * sigma);
            double targetSum = 0.0;
            for (int k = 0; k < outDim; k++) {
                double diff = binToGF(k) - targetGF;
                double t = Math.exp(-(diff * diff) * invTwoVar);
                dLogits[k] = t;
                targetSum += t;
            }

            double crossEntropy = 0.0;
            double invT = 1.0 / Math.max(1e-12, targetSum);
            for (int k = 0; k < outDim; k++) {
                double tgt = dLogits[k] * invT;
                if (tgt > 1e-6) {
                    crossEntropy -= tgt * Math.log(Math.max(1e-7, probs[k]));
                }
                dLogits[k] = clamp((probs[k] - tgt) * sampleWeight, -1.5, 1.5);
            }

            // Backprop Output Layer (w3) -> a2
            Arrays.fill(dA2, 0.0);
            for (int k = 0; k < outDim; k++) {
                double g = dLogits[k];
                gb3[k] += g;
                double[] row = w3[k];
                double[] grow = gw3[k];
                for (int j = 0; j < h2Dim; j++) {
                    dA2[j] += row[j] * g;
                    grow[j] += g * a2[j];
                }
            }

            // Backprop SwiGLU Gated Residual Block -> n1
            Arrays.fill(dN1, 0.0);
            for (int i = 0; i < h2Dim; i++) {
                double da = dA2[i];
                dN1[i] += 0.35 * da;
                double dZv = clamp(da * siluG[i], -1.5, 1.5);
                double sig = sg[i];
                double dSilu = sig * (1.0 + zg[i] * (1.0 - sig));
                double dZg = clamp(da * zv[i] * dSilu, -1.5, 1.5);
                gbv[i] += dZv;
                gbg[i] += dZg;
                double[] rv = wv[i], grv = gwv[i];
                double[] rg = wg[i], grg = gwg[i];
                for (int j = 0; j < h1Dim; j++) {
                    double nv = n1[j];
                    dN1[j] += rv[j] * dZv + rg[j] * dZg;
                    grv[j] += dZv * nv;
                    grg[j] += dZg * nv;
                }
            }

            // Exact Analytic Backprop through RMSNorm1 -> a1
            double invRms = lastInvRms;
            double dot = 0.0;
            for (int i = 0; i < h1Dim; i++) {
                double dn = dN1[i];
                gRmsG1[i] += dn * (a1[i] * invRms);
                dot += (dn * rmsG1[i]) * a1[i];
            }
            double meanDot = dot / h1Dim;
            double invRms2 = invRms * invRms;
            for (int i = 0; i < h1Dim; i++) {
                double gi = dN1[i] * rmsG1[i];
                dA1[i] = invRms * (gi - a1[i] * invRms2 * meanDot);
            }

            // Backprop Layer 1 (SiLU) -> xNorm
            for (int i = 0; i < h1Dim; i++) {
                double sig = s1[i];
                double dSilu = sig * (1.0 + z1[i] * (1.0 - sig));
                double dz1 = clamp(dA1[i] * dSilu, -1.5, 1.5);
                gb1[i] += dz1;
                double[] grow = gw1[i];
                for (int j = 0; j < inDim; j++) {
                    grow[j] += dz1 * xNorm[j];
                }
            }

            return crossEntropy;
        }

        private void applyAdamWStep(double scale) {
            adamStep++;
            b1Pow *= beta1;
            b2Pow *= beta2;
            double warmup = Math.min(1.0, adamStep / 8.0);
            double lrT = learningRate * warmup * Math.sqrt(1.0 - b2Pow) / Math.max(1e-8, 1.0 - b1Pow);
            double oneMinusB1 = 1.0 - beta1;
            double oneMinusB2 = 1.0 - beta2;
            final double eps = 1e-6;

            updateMatrixAdamW(w3, mw3, vw3, gw3, b3, mb3, vb3, gb3, outDim, h2Dim, scale, lrT, oneMinusB1, oneMinusB2, eps);
            updateMatrixAdamW(wg, mwg, vwg, gwg, bg, mbg, vbg, gbg, h2Dim, h1Dim, scale, lrT, oneMinusB1, oneMinusB2, eps);
            updateMatrixAdamW(wv, mwv, vwv, gwv, bv, mbv, vbv, gbv, h2Dim, h1Dim, scale, lrT, oneMinusB1, oneMinusB2, eps);
            updateMatrixAdamW(w1, mw1, vw1, gw1, b1, mb1, vb1, gb1, h1Dim, inDim, scale, lrT, oneMinusB1, oneMinusB2, eps);

            // RMSNorm gamma update (no weight decay on norm gains)
            for (int i = 0; i < h1Dim; i++) {
                double g = gRmsG1[i] * scale;
                mRmsG1[i] = beta1 * mRmsG1[i] + oneMinusB1 * g;
                vRmsG1[i] = beta2 * vRmsG1[i] + oneMinusB2 * g * g;
                rmsG1[i] = clamp(rmsG1[i] - lrT * mRmsG1[i] / (Math.sqrt(vRmsG1[i]) + eps), 0.25, 3.0);
            }
        }

        private void updateMatrixAdamW(
                double[][] w, double[][] m, double[][] v, double[][] gMat,
                double[] b, double[] mb, double[] vb, double[] gb,
                int rows, int cols, double scale, double lrT,
                double oneMinusB1, double oneMinusB2, double eps
        ) {
            double wdStep = lrT * weightDecay;
            for (int i = 0; i < rows; i++) {
                double gBias = gb[i] * scale;
                mb[i] = beta1 * mb[i] + oneMinusB1 * gBias;
                vb[i] = beta2 * vb[i] + oneMinusB2 * gBias * gBias;
                b[i] -= lrT * mb[i] / (Math.sqrt(vb[i]) + eps);

                double[] row = w[i], mrow = m[i], vrow = v[i], grow = gMat[i];
                for (int j = 0; j < cols; j++) {
                    double grad = grow[j] * scale;
                    mrow[j] = beta1 * mrow[j] + oneMinusB1 * grad;
                    vrow[j] = beta2 * vrow[j] + oneMinusB2 * grad * grad;
                    // Decoupled AdamW weight decay (Loshchilov & Hutter)
                    row[j] -= lrT * (mrow[j] / (Math.sqrt(vrow[j]) + eps)) + wdStep * row[j];
                }
            }
        }
    }

    // =========================================================================
    // WEIGHTED DYNAMIC CLUSTERING (k-NN KERNEL DENSITY OVER 21 FEATURES)
    // =========================================================================
    private static final class DynamicClusterer {
        private final int capacity;
        private final double[][] featBuf;
        private final double[] gfBuf;
        private final double[] gfMinBuf;
        private final double[] gfMaxBuf;
        private final double[] virtBuf;
        private final double[] didHitBuf;
        private final double[] weightBuf;
        private final long[] seqBuf;
        private final double[] fWeights;
        private final double virtWeight;
        private final double didHitWeight;
        private int count = 0;
        private int head = 0;
        private long seq = 0;
        private final double decayRate;
        private final double decaySpan;
        private final int[] activeDims;
        private final double[] activeWeights;

        static final double[] MAIN_WEIGHTS = {
                1.5, // 0: distance
                1.3, // 1: flight time
                2.8, // 2: lateral velocity
                1.3, // 3: advancing velocity
                1.7, // 4: acceleration
                1.1, // 5: previous speed
                0.9, // 6: turn rate
                2.4, // 7: forward orbital wall distance
                1.5, // 8: reverse orbital wall distance
                0.8, // 9: direct wall proximity
                1.6, // 10: time since vel change
                2.2, // 11: time since dir change
                1.2, // 12: dist 5 ticks
                1.5, // 13: dist 10 ticks
                1.6, // 14: dist 20 ticks
                1.0, // 15: dist 40 ticks
                0.4, // 16: relative energy
                0.5, // 17: crowd / bullet power
                1.4, // 18: time since decel
                0.7, // 19: sin(relVelHeading) * orbitDir
                0.7, // 20: cos(relVelHeading)
                0.0, // 21: sequential prev GF kept zero in main/surf to prevent k-NN distance noise
                0.0  // 22: fire gap kept zero in main/surf
        };

        // Anti-Surfer profile: sharper emphasis on instantaneous surfing state, decel timer & gentle sequential GF!
        static final double[] ANTISURF_WEIGHTS = {
                1.8, // 0: distance
                2.2, // 1: flight time
                3.2, // 2: lateral velocity
                1.4, // 3: advancing velocity
                2.6, // 4: sign-invariant speed acceleration
                1.0, // 5: previous speed
                0.6, // 6: orbit-invariant turn rate
                2.8, // 7: forward orbital wall distance
                2.0, // 8: reverse orbital wall distance
                1.0, // 9: direct wall proximity
                1.8, // 10: time since vel change
                2.6, // 11: time since dir change
                1.6, // 12: dist 5 ticks
                2.0, // 13: dist 10 ticks
                1.8, // 14: dist 20 ticks
                0.8, // 15: dist 40 ticks
                0.3, // 16: relative energy
                1.1, // 17: bullet power
                2.2, // 18: time since decel (primary Wave Surfer reaction timer!)
                0.5, // 19: sin(relVelHeading) * orbitDir
                0.5, // 20: cos(relVelHeading)
                0.55, // 21: sequential previous real GF (normalized [0,1])
                0.35  // 22: sequential normalized time since last real shot
        };

        // High-SNR 14-feature Anti-Surfer subspace (includes timeSinceVelChange & dist5/10/20 to match AntiDC!)
        static final double[] COMPACT_AS_WEIGHTS = {
                0.6, // 0: distance
                2.4, // 1: flight time
                3.6, // 2: lateral velocity
                1.5, // 3: advancing velocity
                2.6, // 4: sign-invariant speed acceleration
                0.0, // 5: previous speed
                0.0, // 6: turn rate
                3.0, // 7: forward orbital wall distance
                2.0, // 8: reverse orbital wall distance
                0.6, // 9: direct wall proximity
                1.8, // 10: time since vel change (critical vs surfers!)
                2.2, // 11: time since dir change
                1.0, // 12: dist 5 ticks
                1.6, // 13: dist 10 ticks
                0.8, // 14: dist 20 ticks
                0.0, // 15: dist 40 ticks
                0.0, // 16: relative energy
                0.0, // 17: bullet power
                2.0, // 18: time since decel
                0.0, // 19: sin(relHeading)
                0.0, // 20: cos(relHeading)
                0.55, // 21: sequential previous real GF (normalized [0,1])
                0.25  // 22: sequential normalized time since last real shot
        };

        // 12-feature Surfing & Flattener subspace (eliminates blind spots on timeSinceVelChange & dist5/10/20!)
        static final double[] MICRO_SURF_WEIGHTS = {
                0.5, // 0: distance
                2.2, // 1: flight time
                3.4, // 2: lateral velocity
                1.4, // 3: advancing velocity
                2.4, // 4: sign-invariant speed acceleration
                0.0, // 5: previous speed
                0.0, // 6: turn rate
                2.8, // 7: forward orbital wall distance
                1.8, // 8: reverse orbital wall distance
                0.0, // 9: direct wall proximity
                1.6, // 10: time since vel change (guards against anti-surfer tree exploits)
                1.8, // 11: time since dir change
                0.8, // 12: dist 5 ticks
                1.4, // 13: dist 10 ticks (guards against anti-surfer tree exploits)
                0.6, // 14: dist 20 ticks
                0.0, // 15: dist 40 ticks
                0.0, // 16: relative energy
                0.0, // 17: bullet power
                1.8, // 18: time since decel
                0.0, // 19: sin(relHeading)
                0.0, // 20: cos(relHeading)
                0.0, // 21: kept zero for pure high-SNR Wave Surfing & Flattening
                0.0  // 22: fire gap unused in surfing
        };

        // High-SNR Anti-Surfer feature weights + decelTimer + sequential surfer-cycle context
        static final double[] BEEPBOOP_AS_WEIGHTS = {
                0.0, // 0: distance (covered by flight time)
                3.7, // 1: flight time (bft)
                3.2, // 2: lateral velocity
                1.6, // 3: advancing velocity
                5.0, // 4: sign-invariant speed acceleration
                0.0, // 5: previous speed
                0.0, // 6: turn rate
                3.4, // 7: forward orbital wall distance
                2.0, // 8: reverse orbital wall distance
                0.0, // 9: direct wall proximity
                1.5, // 10: time since vel change
                2.4, // 11: time since dir change
                0.0, // 12: dist 5 ticks
                1.2, // 13: dist 10 ticks
                0.0, // 14: dist 20 ticks
                0.0, // 15: dist 40 ticks
                0.0, // 16: relative energy
                0.0, // 17: bullet power
                2.2, // 18: time since decel
                0.0, // 19: sin(relHeading)
                0.0, // 20: cos(relHeading)
                0.50, // 21: sequential previous real GF (normalized [0,1])
                0.25  // 22: sequential normalized time since last real shot
        };

        DynamicClusterer(int capacity, double decayRate, double decaySpan, double[] weights) {
            this(capacity, decayRate, decaySpan, weights, 0.0, 0.0);
        }

        DynamicClusterer(int capacity, double decayRate, double decaySpan, double[] weights, double virtWeight, double didHitWeight) {
            this.capacity = capacity;
            this.decayRate = decayRate;
            this.decaySpan = decaySpan;
            this.fWeights = weights;
            int actCount = 0;
            for (int j = 0; j < NUM_FEATURES; j++) {
                if (weights[j] > 0.0) actCount++;
            }
            this.activeDims = new int[actCount];
            this.activeWeights = new double[actCount];
            int idx = 0;
            for (int j = 0; j < NUM_FEATURES; j++) {
                if (weights[j] > 0.0) {
                    this.activeDims[idx] = j;
                    this.activeWeights[idx] = weights[j];
                    idx++;
                }
            }
            this.virtWeight = virtWeight;
            this.didHitWeight = didHitWeight;
            this.featBuf = new double[capacity][];
            this.gfBuf = new double[capacity];
            this.gfMinBuf = new double[capacity];
            this.gfMaxBuf = new double[capacity];
            this.virtBuf = new double[capacity];
            this.didHitBuf = new double[capacity];
            this.weightBuf = new double[capacity];
            this.seqBuf = new long[capacity];
        }

        void add(double[] features, double gf, double weight) {
            addRange(features, gf - 0.04, gf + 0.04, 0.0, 0.0, weight);
        }

        void addRange(double[] features, double minGF, double maxGF, double virtuality, double didHit, double weight) {
            featBuf[head] = Arrays.copyOf(features, NUM_FEATURES);
            double lo = clamp(Math.min(minGF, maxGF), -1.0, 1.0);
            double hi = clamp(Math.max(minGF, maxGF), -1.0, 1.0);
            if (hi - lo < 0.01) {
                double mid = 0.5 * (lo + hi);
                lo = clamp(mid - 0.005, -1.0, 1.0);
                hi = clamp(mid + 0.005, -1.0, 1.0);
            }
            gfMinBuf[head] = lo;
            gfMaxBuf[head] = hi;
            gfBuf[head] = 0.5 * (lo + hi);
            virtBuf[head] = virtuality;
            didHitBuf[head] = didHit;
            weightBuf[head] = weight;
            seqBuf[head] = ++seq;
            head = (head + 1) % capacity;
            if (count < capacity) count++;
        }

        /** Fast top-K k-NN selection with active-dimension indexing and partial-sum early-exit pruning! */
        private int findTopK(double[] query, int k, double queryVirt, double[] bestD2, int[] bestIdx) {
            int n = count;
            int topK = Math.min(k, n);
            if (topK <= 0) return 0;
            int filled = 0;
            double worstD2 = Double.POSITIVE_INFINITY;
            final int[] dims = this.activeDims;
            final double[] ws = this.activeWeights;
            final int numAct = dims.length;
            final boolean useVirt = this.virtWeight > 0.0;
            final boolean useDidHit = this.didHitWeight > 0.0;

            for (int i = 0; i < n; i++) {
                double d2 = 0.0;
                if (useVirt) {
                    double dv = queryVirt - virtBuf[i];
                    d2 += virtWeight * dv * dv;
                    if (d2 >= worstD2) continue;
                }
                if (useDidHit) {
                    double dh = didHitBuf[i];
                    d2 += didHitWeight * dh * dh;
                    if (d2 >= worstD2) continue;
                }
                double[] f = featBuf[i];
                boolean pruned = false;
                for (int a = 0; a < numAct; a++) {
                    int dim = dims[a];
                    double diff = query[dim] - f[dim];
                    d2 += ws[a] * diff * diff;
                    if (d2 >= worstD2) {
                        pruned = true;
                        break;
                    }
                }
                if (pruned) continue;

                if (filled < topK) {
                    int ins = filled++;
                    while (ins > 0 && d2 < bestD2[ins - 1]) {
                        bestD2[ins] = bestD2[ins - 1];
                        bestIdx[ins] = bestIdx[ins - 1];
                        ins--;
                    }
                    bestD2[ins] = d2;
                    bestIdx[ins] = i;
                    if (filled == topK) {
                        worstD2 = bestD2[topK - 1];
                    }
                } else {
                    int ins = topK - 1;
                    while (ins > 0 && d2 < bestD2[ins - 1]) {
                        bestD2[ins] = bestD2[ins - 1];
                        bestIdx[ins] = bestIdx[ins - 1];
                        ins--;
                    }
                    bestD2[ins] = d2;
                    bestIdx[ins] = i;
                    worstD2 = bestD2[topK - 1];
                }
            }
            return filled;
        }

        /** Exact O(K log K) Sweep-Line over [hitMinGF, hitMaxGF] intervals with softmax similarity weights. */
        double predictSweepLineGF(
                double[] query, int k, double queryVirt,
                double originX, double originY, double dist,
                double absBearing, int orbitDir, double meaFwd, double meaRev,
                Rectangle2D.Double fieldRect
        ) {
            if (count == 0) return Double.NaN;
            int topK = Math.min(k, count);
            double[] dists = new double[topK];
            int[] indices = new int[topK];
            topK = findTopK(query, topK, queryVirt, dists, indices);
            if (topK <= 0) return Double.NaN;

            double refDist = Math.max(0.08, dists[Math.min(topK - 1, topK / 2)]);
            double[][] edges = new double[2 * topK][2]; // {gf, deltaW}
            for (int i = 0; i < topK; i++) {
                int idx = indices[i];
                double simW = Math.exp(-1.55 * (dists[i] / refDist));
                double recencyW = Math.pow(decayRate, (seq - seqBuf[idx]) / decaySpan);
                double w = simW * recencyW * weightBuf[idx];
                edges[2 * i][0] = gfMinBuf[idx];
                edges[2 * i][1] = w;
                edges[2 * i + 1][0] = gfMaxBuf[idx];
                edges[2 * i + 1][1] = -w;
            }
            Arrays.sort(edges, Comparator.comparingDouble(e -> e[0]));
            double height = 0.0;
            double bestH = -1.0;
            double bestGF = Double.NaN;
            for (int i = 0; i < edges.length - 1; i++) {
                height += edges[i][1];
                double nextGF = edges[i + 1][0];
                if (nextGF - edges[i][0] < 1e-6) continue;
                if (height > bestH) {
                    double midGF = 0.5 * (edges[i][0] + nextGF);
                    double ang = gfToAngle(absBearing, orbitDir, midGF, meaFwd, meaRev);
                    if (fieldRect.contains(originX + Math.sin(ang) * dist, originY + Math.cos(ang) * dist)) {
                        bestH = height;
                        bestGF = midGF;
                    }
                }
            }
            return bestGF;
        }

        double[] predict(double[] query, int k, double kernelSigma) {
            double[] out = new double[NUM_BINS];
            if (count == 0) {
                Arrays.fill(out, 1.0 / NUM_BINS);
                return out;
            }

            int topK = Math.min(k, count);
            double[] dists = new double[topK];
            int[] indices = new int[topK];
            topK = findTopK(query, topK, 0.0, dists, indices);

            // Robust median-scaled Gaussian RBF similarity kernel (immune to farthest-neighbor outliers!)
            double refDist = Math.max(0.08, dists[Math.min(topK - 1, topK / 2)]);
            double invTwoSigma2 = 1.0 / (2.0 * kernelSigma * kernelSigma);
            double sum = 0.0;
            for (int i = 0; i < topK; i++) {
                int idx = indices[i];
                double simW = Math.exp(-1.45 * (dists[i] / refDist));
                double recencyW = Math.pow(decayRate, (seq - seqBuf[idx]) / decaySpan);
                double w = simW * recencyW * weightBuf[idx];
                double gf = gfBuf[idx];
                for (int b = 0; b < NUM_BINS; b++) {
                    double diff = binToGF(b) - gf;
                    double v = w * Math.exp(-(diff * diff) * invTwoSigma2);
                    out[b] += v;
                    sum += v;
                }
            }

            if (sum > 1e-12) {
                for (int b = 0; b < NUM_BINS; b++) out[b] /= sum;
            } else {
                Arrays.fill(out, 1.0 / NUM_BINS);
            }
            return out;
        }

        /** Zero-quantization continuous KDE peak finder directly on top-K weighted k-NN samples! */
        double predictContinuousGF(
                double[] query, int k, double halfBotGF,
                double originX, double originY, double dist,
                double absBearing, int orbitDir, double meaFwd, double meaRev,
                Rectangle2D.Double fieldRect
        ) {
            if (count == 0) return Double.NaN;
            int topK = Math.min(k, count);
            double[] dists = new double[topK];
            int[] indices = new int[topK];
            topK = findTopK(query, topK, 0.0, dists, indices);
            if (topK <= 0) return Double.NaN;

            double refDist = Math.max(0.08, dists[Math.min(topK - 1, topK / 2)]);
            double[] sampleGfs = new double[topK];
            double[] sampleWs = new double[topK];
            for (int i = 0; i < topK; i++) {
                int idx = indices[i];
                double simW = Math.exp(-1.45 * (dists[i] / refDist));
                double recencyW = Math.pow(decayRate, (seq - seqBuf[idx]) / decaySpan);
                sampleGfs[i] = gfBuf[idx];
                sampleWs[i] = simW * recencyW * weightBuf[idx];
            }
            return peakContinuousKde(sampleGfs, sampleWs, topK, Math.max(0.052, halfBotGF * 1.15),
                    originX, originY, dist, absBearing, orbitDir, meaFwd, meaRev, fieldRect);
        }

        /** Appends top-K weighted continuous (gf, weight) samples into shared buffers for multi-scale pooled KDE! */
        int appendKdeSamples(double[] query, int k, double scaleW, double[] outGfs, double[] outWs, int offset) {
            if (count == 0) return offset;
            int topK = Math.min(k, Math.min(count, outGfs.length - offset));
            if (topK <= 0) return offset;
            double[] dists = new double[topK];
            int[] indices = new int[topK];
            topK = findTopK(query, topK, 0.0, dists, indices);

            double refDist = Math.max(0.08, dists[Math.min(topK - 1, topK / 2)]);
            for (int i = 0; i < topK; i++) {
                int idx = indices[i];
                double simW = Math.exp(-1.45 * (dists[i] / refDist));
                double recencyW = Math.pow(decayRate, (seq - seqBuf[idx]) / decaySpan);
                outGfs[offset] = gfBuf[idx];
                outWs[offset] = scaleW * simW * recencyW * weightBuf[idx];
                offset++;
            }
            return offset;
        }
    }

    /** Exact zero-quantization continuous KDE peak finder with battlefield bounds check! */
    private static double peakContinuousKde(
            double[] gfs, double[] ws, int m, double bw,
            double originX, double originY, double dist,
            double absBearing, int orbitDir, double meaFwd, double meaRev,
            Rectangle2D.Double fieldRect
    ) {
        if (m <= 0) return Double.NaN;
        double invTwoBw2 = 1.0 / (2.0 * bw * bw);
        double bestGf = Double.NaN;
        double bestDens = -1.0;

        for (int i = 0; i < m; i++) {
            double cand = clamp(gfs[i], -1.0, 1.0);
            double ang = gfToAngle(absBearing, orbitDir, cand, meaFwd, meaRev);
            if (!fieldRect.contains(originX + Math.sin(ang) * dist, originY + Math.cos(ang) * dist)) continue;
            double dens = 0.0;
            for (int j = 0; j < m; j++) {
                double d = cand - gfs[j];
                dens += ws[j] * Math.exp(-(d * d) * invTwoBw2);
            }
            if (dens > bestDens) {
                bestDens = dens;
                bestGf = cand;
            }
        }
        if (Double.isNaN(bestGf)) return Double.NaN;

        // 1-step mean-shift refinement around the continuous peak for sub-pixel accuracy!
        double num = 0.0, den = 0.0;
        for (int j = 0; j < m; j++) {
            double d = bestGf - gfs[j];
            double w = ws[j] * Math.exp(-(d * d) * invTwoBw2);
            num += w * gfs[j];
            den += w;
        }
        if (den > 1e-12) {
            double refined = clamp(num / den, -1.0, 1.0);
            double ang = gfToAngle(absBearing, orbitDir, refined, meaFwd, meaRev);
            if (fieldRect.contains(originX + Math.sin(ang) * dist, originY + Math.cos(ang) * dist)) {
                return refined;
            }
        }
        return bestGf;
    }

    // =========================================================================
    // 1v1 10-FEATURE DC-PIF & REAL-FIRE ANTI-SURFER DC-PIF ENGINE
    // =========================================================================
    private static final class DcPif1v1 {
        private static final int CAP = 3200;
        private static final int FEAT_DIM = 10;
        private static final int[] FEAT_IDX = {1, 2, 3, 4, 7, 8, 10, 11, 13, 14};
        private static final double[] FEAT_W = {2.4, 3.8, 1.5, 2.5, 3.0, 2.0, 1.6, 2.6, 1.8, 1.4};

        private final int[] roundArr = new int[CAP];
        private final long[] timeArr = new long[CAP];
        private final double[] velArr = new double[CAP];
        private final double[] dhArr = new double[CAP];
        private final byte[] moveDirArr = new byte[CAP];
        private final byte[] latDirArr = new byte[CAP];
        private final boolean[] realFireArr = new boolean[CAP];
        private final float[][] featArr = new float[CAP][FEAT_DIM];

        int count = 0;
        int realFireCount = 0;
        private int head = 0;
        private int lastIdx = -1;

        void record(int round, long time, double vel, double dh, int moveDir, int latDir, double[] f21) {
            if (count == CAP && realFireArr[head]) {
                realFireCount = Math.max(0, realFireCount - 1);
            }
            roundArr[head] = round;
            timeArr[head] = time;
            velArr[head] = vel;
            dhArr[head] = dh;
            moveDirArr[head] = (byte) (moveDir >= 0 ? 1 : -1);
            latDirArr[head] = (byte) (latDir >= 0 ? 1 : -1);
            realFireArr[head] = false;
            float[] dst = featArr[head];
            for (int j = 0; j < FEAT_DIM; j++) {
                dst[j] = (float) f21[FEAT_IDX[j]];
            }
            lastIdx = head;
            head = (head + 1) % CAP;
            if (count < CAP) count++;
        }

        void markLastRealFire() {
            if (lastIdx >= 0 && !realFireArr[lastIdx]) {
                realFireArr[lastIdx] = true;
                realFireCount++;
            }
        }

        double[] predict(
                int curRound, long curTime, double[] q21, int curMoveDir, int curLatDir,
                double tx, double ty, double th, double originX, double originY, double bulletSpeed,
                double absBearing, double meaFwd, double meaRev, double halfBotGF,
                Rectangle2D.Double fieldRect, boolean realFireOnly, double[] continuousOut
        ) {
            double[] out = new double[NUM_BINS];
            int minReq = realFireOnly ? 5 : 16;
            if ((realFireOnly ? realFireCount : count) < minReq) {
                Arrays.fill(out, 1.0 / NUM_BINS);
                return out;
            }

            float[] q = new float[FEAT_DIM];
            for (int j = 0; j < FEAT_DIM; j++) q[j] = (float) q21[FEAT_IDX[j]];

            int targetK = realFireOnly
                    ? Math.min(24, Math.max(5, realFireCount / 3))
                    : Math.min(34, Math.max(8, count / 12));
            double[] bestD2 = new double[targetK];
            int[] bestIdx = new int[targetK];
            Arrays.fill(bestD2, Double.POSITIVE_INFINITY);
            Arrays.fill(bestIdx, -1);

            int maxScan = realFireOnly ? count : Math.min(count, 2000);
            int p = (head - 2 + CAP) % CAP;
            for (int n = 0; n < maxScan - 2; n++) {
                int idx = p;
                p = (p - 1 + CAP) % CAP;
                if (realFireOnly && !realFireArr[idx]) continue;
                if (roundArr[idx] == curRound && (curTime - timeArr[idx]) < 14) continue;
                int nextIdx = (idx + 1) % CAP;
                if (nextIdx == head || roundArr[nextIdx] != roundArr[idx] || timeArr[nextIdx] != timeArr[idx] + 1) continue;

                float[] f = featArr[idx];
                double d2 = 0.0;
                for (int j = 0; j < FEAT_DIM; j++) {
                    double diff = q[j] - f[j];
                    d2 += FEAT_W[j] * diff * diff;
                }
                if (d2 >= bestD2[targetK - 1]) continue;
                int ins = targetK - 1;
                while (ins > 0 && d2 < bestD2[ins - 1]) {
                    bestD2[ins] = bestD2[ins - 1];
                    bestIdx[ins] = bestIdx[ins - 1];
                    ins--;
                }
                bestD2[ins] = d2;
                bestIdx[ins] = idx;
            }

            int found = 0;
            while (found < targetK && bestIdx[found] >= 0) found++;
            if (found < 3) {
                Arrays.fill(out, 1.0 / NUM_BINS);
                return out;
            }
            double refD2 = Math.max(0.12, bestD2[found / 2]);
            double[] sampleGfs = new double[found];
            double[] sampleWs = new double[found];
            int valid = 0;

            double maxX = fieldRect.getMaxX();
            double maxY = fieldRect.getMaxY();
            double bw = Math.max(0.036, halfBotGF * 0.85);
            double invTwoBw2 = 1.0 / (2.0 * bw * bw);
            double sum = 0.0;

            for (int k = 0; k < found; k++) {
                int h0 = bestIdx[k];
                int hRound = roundArr[h0];
                double signV = (moveDirArr[h0] * curMoveDir < 0) ? -1.0 : 1.0;
                double signH = (latDirArr[h0] * curLatDir < 0) ? -1.0 : 1.0;

                double sx = tx, sy = ty, sh = th;
                int cur = h0;
                boolean hitWall = false;
                for (int t = 1; t <= 82; t++) {
                    int next = (cur + 1) % CAP;
                    if (next == head || roundArr[next] != hRound || timeArr[next] != timeArr[cur] + 1) break;
                    cur = next;
                    sh = Utils.normalAbsoluteAngle(sh + dhArr[cur] * signH);
                    double v = velArr[cur] * signV;
                    double nx = sx + Math.sin(sh) * v;
                    double ny = sy + Math.cos(sh) * v;
                    if (nx < WALL_MARGIN || nx > maxX || ny < WALL_MARGIN || ny > maxY) {
                        hitWall = true;
                        sx = clamp(nx, WALL_MARGIN, maxX);
                        sy = clamp(ny, WALL_MARGIN, maxY);
                        break;
                    }
                    sx = nx;
                    sy = ny;
                    if (Point2D.distance(originX, originY, sx, sy) <= (t + 0.5) * bulletSpeed) break;
                }

                double ang = absoluteBearing(originX, originY, sx, sy);
                double off = Utils.normalRelativeAngle(ang - absBearing);
                double gf = offsetToGF(off, curLatDir, meaFwd, meaRev);
                double w = Math.exp(-1.45 * (bestD2[k] / refD2)) * (hitWall ? 0.35 : 1.0);
                sampleGfs[valid] = gf;
                sampleWs[valid] = w;
                valid++;

                for (int b = 0; b < NUM_BINS; b++) {
                    double d = binToGF(b) - gf;
                    double val = w * Math.exp(-(d * d) * invTwoBw2);
                    out[b] += val;
                    sum += val;
                }
            }

            if (sum > 1e-12) {
                for (int b = 0; b < NUM_BINS; b++) out[b] /= sum;
            } else {
                Arrays.fill(out, 1.0 / NUM_BINS);
            }
            if (continuousOut != null && valid >= 2) {
                double distNow = Point2D.distance(originX, originY, tx, ty);
                continuousOut[0] = peakContinuousKde(
                        sampleGfs, sampleWs, valid, Math.max(0.032, halfBotGF * 0.90),
                        originX, originY, distNow, absBearing, curLatDir, meaFwd, meaRev, fieldRect
                );
            }
            return out;
        }
    }

    // =========================================================================
    // SYMBOLIC PLAY-IT-FORWARD (PIF) KINEMATIC PATTERN MATCHER GUN
    // =========================================================================
    private static final class PatternMatcher {
        private static final int CAP = 3200;
        private static final int MATCH_LEN = 10;
        private static final int TOP_K = 12;

        private final double[] vel = new double[CAP];
        private final double[] dHead = new double[CAP];
        private final double[] wallN = new double[CAP];
        private final boolean[] cont = new boolean[CAP];
        private int count = 0;
        private int head = 0;

        void clear() {
            count = 0;
            head = 0;
        }

        void record(double v, double dh, double wallNorm, boolean continuous) {
            vel[head] = v;
            dHead[head] = dh;
            wallN[head] = wallNorm;
            cont[head] = continuous;
            head = (head + 1) % CAP;
            if (count < CAP) count++;
        }

        double[] predict(
                double startX, double startY, double startH, double startV,
                double originX, double originY, double bulletSpeed,
                double absBearing, int orbitDir, double meaFwd, double meaRev,
                Rectangle2D.Double fieldRect
        ) {
            double[] out = new double[NUM_BINS];
            if (count < MATCH_LEN + 25) {
                Arrays.fill(out, 1.0 / NUM_BINS);
                return out;
            }

            // Verify current tail has continuous ticks
            int tailLen = 0;
            for (int l = 0; l < MATCH_LEN; l++) {
                int idx = (head - 1 - l + CAP * 2) % CAP;
                tailLen++;
                if (!cont[idx]) break;
            }
            if (tailLen < 4) {
                Arrays.fill(out, 1.0 / NUM_BINS);
                return out;
            }

            // Search up to last 1600 recorded ticks for best matching kinematic snippets
            int maxSearch = Math.min(count - tailLen - 20, 1600);
            double[] bestErr = new double[TOP_K];
            int[] bestPos = new int[TOP_K];
            Arrays.fill(bestErr, Double.POSITIVE_INFINITY);
            Arrays.fill(bestPos, -1);

            for (int back = 18; back < maxSearch; back++) {
                int candEnd = (head - 1 - back + CAP * 2) % CAP;
                double err = 0.0;
                boolean ok = true;
                for (int l = 0; l < tailLen; l++) {
                    int cIdx = (candEnd - l + CAP * 2) % CAP;
                    int tIdx = (head - 1 - l + CAP * 2) % CAP;
                    if (l > 0 && !cont[(cIdx + 1) % CAP]) {
                        ok = false;
                        break;
                    }
                    double dv = (vel[cIdx] - vel[tIdx]) / 8.0;
                    double dh = (dHead[cIdx] - dHead[tIdx]) / 0.18;
                    double dw = (wallN[cIdx] - wallN[tIdx]);
                    // Weight more recent ticks in the sequence slightly higher
                    double lw = 1.0 + (tailLen - l) * 0.15;
                    err += lw * (dv * dv * 1.4 + dh * dh * 1.8 + dw * dw * 0.35);
                    if (err >= bestErr[TOP_K - 1]) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) continue;

                // Insert into sorted top-K list
                int ins = TOP_K - 1;
                while (ins > 0 && err < bestErr[ins - 1]) {
                    bestErr[ins] = bestErr[ins - 1];
                    bestPos[ins] = bestPos[ins - 1];
                    ins--;
                }
                bestErr[ins] = err;
                bestPos[ins] = candEnd;
            }

            // Play each matched sequence forward tick-by-tick until bullet interception!
            double invTwoSigma2 = 1.0 / (2.0 * 0.065 * 0.065);
            double sum = 0.0;
            double maxX = fieldRect.getMaxX();
            double maxY = fieldRect.getMaxY();

            for (int k = 0; k < TOP_K; k++) {
                if (bestPos[k] < 0) break;
                double sx = startX;
                double sy = startY;
                double sh = startH;
                int cursor = bestPos[k];
                boolean hit = false;

                for (int t = 1; t <= 85; t++) {
                    cursor = (cursor + 1) % CAP;
                    if (cursor == head || !cont[cursor]) break;
                    sh = Utils.normalAbsoluteAngle(sh + dHead[cursor]);
                    double sv = vel[cursor];
                    sx = clamp(sx + Math.sin(sh) * sv, WALL_MARGIN, maxX);
                    sy = clamp(sy + Math.cos(sh) * sv, WALL_MARGIN, maxY);

                    if (Point2D.distance(originX, originY, sx, sy) <= t * bulletSpeed) {
                        hit = true;
                        break;
                    }
                }
                if (!hit) continue;

                double predAng = absoluteBearing(originX, originY, sx, sy);
                double offset = Utils.normalRelativeAngle(predAng - absBearing);
                double gf = offsetToGF(offset, orbitDir, meaFwd, meaRev);
                double w = 1.0 / (0.04 + bestErr[k]);

                for (int b = 0; b < NUM_BINS; b++) {
                    double diff = binToGF(b) - gf;
                    double v = w * Math.exp(-(diff * diff) * invTwoSigma2);
                    out[b] += v;
                    sum += v;
                }
            }

            if (sum > 1e-12) {
                for (int b = 0; b < NUM_BINS; b++) out[b] /= sum;
            } else {
                Arrays.fill(out, 1.0 / NUM_BINS);
            }
            return out;
        }
    }

    // =========================================================================
    // MELEE 2D DC-PIF ENGINE (L2-KDTREE + SUB-TICK 2D PLAY-IT-FORWARD)
    // Uses 12-dim reflection-invariant Melee features (walls, nearest neighbor,
    // and alive-opponent count, independent of our own bearing) + recency-weighted
    // Top-11 adaptive Gaussian kernel!
    // =========================================================================
    private static final class PifPoint {
        final double x, y;
        double w;

        PifPoint(double x, double y, double w) {
            this.x = x;
            this.y = y;
            this.w = w;
        }
    }

    private static final class SweepEvent {
        final double angle;
        final double delta;
        final int enemyIdx;
        final boolean isSoft;

        SweepEvent(double angle, double delta, int enemyIdx, boolean isSoft) {
            this.angle = angle;
            this.delta = delta;
            this.enemyIdx = enemyIdx;
            this.isSoft = isSoft;
        }
    }

    private static final class MeleePifGun {
        private static final int TAPE_CAP = 12000;
        private static final int KNN_CAP = 10000;
        private static final int MELEE_FEATS = 12;
        private static final int CORE_FEATS = 6;
        private static final int MAX_K = 100;

        // Per-scan 2D trajectory tape (supports full 35-round Melee history via exact timestamps!)
        private final int[] roundArr = new int[TAPE_CAP];
        private final long[] timeArr = new long[TAPE_CAP];
        private final double[] xArr = new double[TAPE_CAP];
        private final double[] yArr = new double[TAPE_CAP];
        private final double[] hArr = new double[TAPE_CAP];
        private final int[] neighSideArr = new int[TAPE_CAP];
        private final long[] seqArr = new long[TAPE_CAP];
        private int tapeHead = 0;
        private int tapeCount = 0;
        private int lastTapeIdx = -1;
        private long seq = 0;

        // Dual-Tree Squared L2 Euclidean KD-Tree ensemble:
        //   1) 12-dim Full Context Tree (deep multi-round precision)
        //   2) 6-dim Core Kinematics Tree (rapid Round 1-8 lock-on without curse of dimensionality!)
        private final DuelEngine.KdTreeEuclidean<Integer> kdTree = new DuelEngine.KdTreeEuclidean<>(MELEE_FEATS, KNN_CAP);
        private final DuelEngine.KdTreeEuclidean<Integer> coreTree = new DuelEngine.KdTreeEuclidean<>(CORE_FEATS, KNN_CAP);
        private final ArrayDeque<double[]> pendingFeats = new ArrayDeque<>(48);
        private final ArrayDeque<double[]> pendingCoreFeats = new ArrayDeque<>(48);
        private final ArrayDeque<Integer> pendingTapeIdx = new ArrayDeque<>(48);
        private int pendingRound = -1;
        private double[] latestFeats = null;
        private double[] latestCoreFeats = null;

        void record(
                int roundNum, long time, double x, double y, double heading,
                double velocity, double rateDH, int moveDir, int neighborSide, double[] feats, double[] coreFeats
        ) {
            if (roundNum != pendingRound) {
                pendingFeats.clear();
                pendingCoreFeats.clear();
                pendingTapeIdx.clear();
                pendingRound = roundNum;
            }
            int idx = tapeHead;
            roundArr[idx] = roundNum;
            timeArr[idx] = time;
            xArr[idx] = x;
            yArr[idx] = y;
            hArr[idx] = heading;
            neighSideArr[idx] = neighborSide;
            seqArr[idx] = ++seq;
            tapeHead = (tapeHead + 1) % TAPE_CAP;
            if (tapeCount < TAPE_CAP) tapeCount++;
            lastTapeIdx = idx;

            latestFeats = feats;
            latestCoreFeats = coreFeats;
            // Flush matured points (>=22 ticks of future trajectory recorded!) into both L2 KD-Trees
            while (!pendingTapeIdx.isEmpty()) {
                int oldIdx = pendingTapeIdx.peekFirst();
                if (time - timeArr[oldIdx] >= 22) {
                    pendingTapeIdx.pollFirst();
                    double[] oldF = pendingFeats.pollFirst();
                    double[] oldC = pendingCoreFeats.pollFirst();
                    kdTree.addPoint(oldF, oldIdx);
                    coreTree.addPoint(oldC, oldIdx);
                } else {
                    break;
                }
            }
            pendingFeats.addLast(feats);
            pendingCoreFeats.addLast(coreFeats);
            pendingTapeIdx.addLast(idx);
        }

        List<PifPoint> predictCloud(
                int curRound, long fireTime, double originX, double originY,
                double bulletSpeed, Rectangle2D.Double fieldRect,
                double extX, double extY, double extH, double curVel, double curDH
        ) {
            List<PifPoint> cloud = new ArrayList<>(MAX_K + 44);

            // 1) Always include exact kinematic Circular + Linear anchors (crushes Round 1 cold-start!)
            double maxX = fieldRect.getMaxX();
            double maxY = fieldRect.getMaxY();
            int nTree = kdTree.size();
            double anchorWeight = (nTree < 25) ? 1.5 : 0.08;
            addKinematicAnchor(cloud, originX, originY, bulletSpeed, fieldRect, extX, extY, extH, curVel, curDH, anchorWeight * 0.70, maxX, maxY);
            addKinematicAnchor(cloud, originX, originY, bulletSpeed, fieldRect, extX, extY, extH, curVel, 0.0, anchorWeight * 0.30, maxX, maxY);

            if (lastTapeIdx < 0 || latestFeats == null || nTree < 8) {
                return cloud;
            }

            // Current scan reference node
            double curX = xArr[lastTapeIdx];
            double curY = yArr[lastTapeIdx];
            double curH = hArr[lastTapeIdx];
            long curTime = timeArr[lastTapeIdx];
            int curNeighSide = neighSideArr[lastTapeIdx];
            double sinCurH = Math.sin(curH);
            double cosCurH = Math.cos(curH);

            // 2) Dual-Tree Query: Full 12-Dim Tree + Compact 6-Dim Core Tree (fast early-round generalization!)
            int dynK = Math.min(MAX_K, Math.max(8, (int) Math.ceil(Math.sqrt(nTree))));
            double fullTreeWeight = clamp(0.55 + 0.20 * (nTree / 1200.0), 0.55, 0.75);
            double coreTreeWeight = 1.0 - fullTreeWeight;
            appendTreePifPoints(kdTree, latestFeats, dynK, fullTreeWeight, cloud,
                    fireTime, originX, originY, bulletSpeed, fieldRect,
                    curX, curY, curTime, curNeighSide, sinCurH, cosCurH);
            if (latestCoreFeats != null) {
                int coreK = Math.min(40, Math.max(8, (int) Math.ceil(Math.sqrt(nTree) * 0.75)));
                appendTreePifPoints(coreTree, latestCoreFeats, coreK, coreTreeWeight, cloud,
                        fireTime, originX, originY, bulletSpeed, fieldRect,
                        curX, curY, curTime, curNeighSide, sinCurH, cosCurH);
            }
            return cloud;
        }

        private void appendTreePifPoints(
                DuelEngine.KdTreeEuclidean<Integer> tree, double[] queryFeats, int kReq, double treeScale,
                List<PifPoint> cloud, long fireTime, double originX, double originY,
                double bulletSpeed, Rectangle2D.Double fieldRect,
                double curX, double curY, long curTime, int curNeighSide, double sinCurH, double cosCurH
        ) {
            List<DuelEngine.KdEntry<Integer>> rawNbrs = tree.nearestNeighbor(queryFeats, kReq);
            if (rawNbrs.isEmpty()) return;
            rawNbrs.sort(Comparator.comparingDouble(e -> e.distance));

            List<DuelEngine.KdEntry<Integer>> validNbrs = new ArrayList<>(rawNbrs.size());
            for (int k = 0; k < rawNbrs.size(); k++) {
                DuelEngine.KdEntry<Integer> ent = rawNbrs.get(k);
                int h0 = ent.value;
                if (seq - seqArr[h0] > TAPE_CAP - 100) continue;
                validNbrs.add(ent);
            }
            if (validNbrs.isEmpty()) return;

            int topN = Math.min(11, validNbrs.size());
            double sumTop = 0.0;
            for (int i = 0; i < topN; i++) {
                sumTop += Math.sqrt(Math.max(0.0, validNbrs.get(i).distance));
            }
            double avgTop = Math.max(1e-6, sumTop / topN);
            double invTwoSigmaSq = 0.5 / (avgTop * avgTop);
            double invCount = treeScale / validNbrs.size();

            for (int k = 0; k < validNbrs.size(); k++) {
                DuelEngine.KdEntry<Integer> ent = validNbrs.get(k);
                int h0 = ent.value;

                int hRound = roundArr[h0];
                long h0Time = timeArr[h0];
                double h0X = xArr[h0];
                double h0Y = yArr[h0];
                double h0H = hArr[h0];
                double sinH0 = Math.sin(h0H);
                double cosH0 = Math.cos(h0H);
                double latSign = (neighSideArr[h0] * curNeighSide < 0) ? -1.0 : 1.0;

                double prevT = curTime;
                double prevX = curX;
                double prevY = curY;
                boolean hasPrev = true;

                int cursor = h0;
                for (int step = 1; step <= 75; step++) {
                    cursor = (cursor + 1) % TAPE_CAP;
                    if (cursor == tapeHead) break;
                    if (roundArr[cursor] != hRound) break;
                    long dtHist = timeArr[cursor] - h0Time;
                    if (dtHist <= 0 || dtHist > 120) break;

                    double dx = xArr[cursor] - h0X;
                    double dy = yArr[cursor] - h0Y;
                    double fwd = dx * sinH0 + dy * cosH0;
                    double lat = (dx * cosH0 - dy * sinH0) * latSign;
                    double px = curX + fwd * sinCurH + lat * cosCurH;
                    double py = curY + fwd * cosCurH - lat * sinCurH;
                    double predT = curTime + dtHist;

                    double flightT = (predT - fireTime) + 0.5;
                    if (flightT >= 0.0) {
                        double bR = flightT * bulletSpeed;
                        double dSq = Point2D.distanceSq(originX, originY, px, py);
                        if (bR * bR >= dSq) {
                            double ix = px, iy = py;
                            if (hasPrev && predT > prevT) {
                                double loT = prevT, hiT = predT;
                                double spanT = predT - prevT;
                                for (int it = 0; it < 12; it++) {
                                    double midT = 0.5 * (loT + hiT);
                                    double frac = (midT - prevT) / spanT;
                                    double mx = prevX + (px - prevX) * frac;
                                    double my = prevY + (py - prevY) * frac;
                                    double mr = ((midT - fireTime) + 0.5) * bulletSpeed;
                                    if (mr >= 0.0 && mr * mr >= Point2D.distanceSq(originX, originY, mx, my)) {
                                        hiT = midT;
                                        ix = mx;
                                        iy = my;
                                    } else {
                                        loT = midT;
                                    }
                                    if (hiT - loT <= 0.01) break;
                                }
                            }
                            if (fieldRect.contains(ix, iy)) {
                                double recW = Math.pow(0.9996, Math.min(4000, seq - seqArr[h0]));
                                double simW = Math.exp(-ent.distance * invTwoSigmaSq) * recW * invCount;
                                cloud.add(new PifPoint(ix, iy, simW));
                            }
                            break;
                        }
                    }

                    prevT = predT;
                    prevX = px;
                    prevY = py;
                    hasPrev = true;
                }
            }
        }

        private static void addKinematicAnchor(
                List<PifPoint> cloud, double originX, double originY, double bulletSpeed,
                Rectangle2D.Double fieldRect, double tx, double ty, double th, double tv, double dH,
                double weight, double maxX, double maxY
        ) {
            double sx = tx, sy = ty, sh = th;
            for (int t = 1; t <= 85; t++) {
                sh = Utils.normalAbsoluteAngle(sh + dH);
                double nx = sx + Math.sin(sh) * tv;
                double ny = sy + Math.cos(sh) * tv;
                if (nx < WALL_MARGIN || nx > maxX || ny < WALL_MARGIN || ny > maxY) {
                    sx = clamp(nx, WALL_MARGIN, maxX);
                    sy = clamp(ny, WALL_MARGIN, maxY);
                    break;
                }
                sx = nx;
                sy = ny;
                if (Point2D.distance(originX, originY, sx, sy) <= (t + 0.5) * bulletSpeed) {
                    break;
                }
            }
            if (fieldRect.contains(sx, sy)) {
                cloud.add(new PifPoint(sx, sy, weight));
            }
        }
    }

    // =========================================================================
    // PER-OPPONENT AI MODEL (12-GUN PORTFOLIO + ONLINE 5-MODEL SURF META-ENSEMBLE)
    // =========================================================================
    private static final class EnemyModel {
        static final int NUM_GUNS = 12;
        static final int G_MAIN_NN = 0;
        static final int G_MAIN_DC = 1;
        static final int G_ANTISURF_NN = 2;
        static final int G_ANTISURF_DC = 3;
        static final int G_COMPACT_AS = 4;
        static final int G_FAST_SURF_DC = 5;
        static final int G_PIF = 6;
        static final int G_CIRC = 7;
        static final int G_ANTISURF_ENS = 8;
        static final int G_ENSEMBLE = 9;
        static final int G_AS_PIF = 10;
        static final int G_SWEEP_AS = 11;
        static final String[] GUN_NAMES = {
                "AdamNN", "MainDC", "AntiNN", "AntiDC", "CompAS", "FastAS", "DC-PIF", "Circ", "AntiMix", "Hybrid", "AS-PIF", "SweepAS"
        };

        final String name;

        // Gun AI Models
        final ResidualMLP mainGunNN;
        final ResidualMLP antiSurfNN;
        final DynamicClusterer mainGunDC;
        final DynamicClusterer antiSurfDC;
        final DynamicClusterer compactAS;
        final DynamicClusterer fastSurfDC;
        final DynamicClusterer sweepVirtAS; // Virtuality-aware exact-interval Sweep-Line Anti-Surfer
        final PatternMatcher pifMatcher;
        final DcPif1v1 dcPif1v1;
        final MeleePifGun meleePif;

        // Surfing AI Models (analytical + multi-segmented VCS + multi-scale compact + 23-feat NN/DC + dual-window flattener + APM + Melee DC)
        final ResidualMLP surfNN;
        final DynamicClusterer surfDC;
        final DynamicClusterer compactSurfDC;
        final DynamicClusterer fastSurfHitDC;
        final DynamicClusterer flattenerDC;
        final DynamicClusterer fastFlattenerDC;
        final DynamicClusterer meleeSurfDC;

        // Multi-Segmented VCS Surfing Buffers (5 tiers including reversal & decel timing!)
        final double[] vcsSurf0 = new double[NUM_BINS];
        final double[][][] vcsSurf1 = new double[4][3][NUM_BINS];     // [latVel4][accel3]
        final double[][][] vcsSurf2 = new double[4][3][NUM_BINS];     // [bft4][wallFwd3]
        final double[][][][] vcsSurf3 = new double[3][3][3][NUM_BINS];// [latVel3][accel3][wallFwd3]
        final double[][][] vcsSurf4 = new double[3][3][NUM_BINS];     // [dirChg3][decel3]

        // Multi-Segmented VCS Flattener Buffers (4 tiers including decel timing!)
        final double[] vcsFlat0 = new double[NUM_BINS];
        final double[][][] vcsFlat1 = new double[4][3][NUM_BINS];     // [latVel4][wallFwd3]
        final double[][][] vcsFlat2 = new double[4][3][NUM_BINS];     // [bft4][accel3]
        final double[][][] vcsFlat3 = new double[4][3][NUM_BINS];     // [latVel4][decel3]
        int vcsFlatVisits = 0;

        // Sequential context features for alternating Wave Surfers (f[21], f[22])
        double lastRealExactGf = 0.0;
        double prevSurfHitGf = 0.0;

        // Online 6-model surfing meta-ensemble scores:
        // [0]=Analytical(HOT+Lin+Circ), [1]=CompactDC, [2]=FullNN+DC, [3]=StatFlattener, [4]=APMFlattener, [5]=VcsSurf
        final double[] surfModelScore = new double[6];
        final double[] surfModelWeight = new double[6];
        double enemyBulletPower = 1.9;

        // Virtual Gun accuracy trackers:
        // Properly weight-normalized realVG (decay 0.990 = ~100-shot window, zero noise thrashing!) + fastRealVG (0.965 = ~28-shot window)
        final double[] allVG = new double[NUM_GUNS];
        final double[] realVgScore = new double[NUM_GUNS];
        final double[] realVgWeight = new double[NUM_GUNS];
        final double[] fastRealVgScore = new double[NUM_GUNS];
        final double[] fastRealVgWeight = new double[NUM_GUNS];
        int realWavesEvaluated = 0;

        int realShots = 0;
        int realHits = 0;
        double recentShotWeight = 0.0;
        double recentHitSum = 0.0;
        double myBulletSpeedSum = 0.0;
        double myBulletSpeedWeight = 0.0;
        double myShotDistSum = 0.0;
        double myShotDistWeight = 0.0;
        int surfHits = 0;
        int surfWavesSeen = 0;
        int meleeSurfHits = 0;
        int meleeShots = 0;
        int meleeHits = 0;
        double meleeRecentShots = 0.0;
        double meleeRecentHits = 0.0;
        final double[] meleeAimW = {0.75, 1.0, 0.80, 1.45};
        final double[] meleeGfBins = new double[NUM_BINS];
        double meleeGfMax = 1e-6;
        final double[] meleeCrossGfBins = new double[NUM_BINS];
        double meleeCrossGfMax = 1e-6;
        int meleeCrossHits = 0;
        final double[] meleeFlatBins = new double[NUM_BINS];
        double meleeFlatMax = 1e-6;
        int meleeFlatVisits = 0;
        double rollingEnemyHitRate = 0.0;

        EnemyModel(String name) {
            this.name = name;
            long seed = name.hashCode() * 31L + 1337L;
            // Main Gun Mini-Batch Adam ResidualMLP (23 -> 36 -> 24 -> 47)
            this.mainGunNN = new ResidualMLP(NUM_FEATURES, 36, 24, NUM_BINS, 0.0085, 0.85, 1.5e-4, seed);
            // Anti-Surfer Mini-Batch Adam ResidualMLP (trained EXCLUSIVELY on REAL bullets!)
            this.antiSurfNN = new ResidualMLP(NUM_FEATURES, 28, 20, NUM_BINS, 0.016, 0.80, 2.5e-4, seed ^ 0x55AA);
            // High-capacity Main DC (k-NN) over all waves
            this.mainGunDC = new DynamicClusterer(2400, 0.97, 55.0, DynamicClusterer.MAIN_WEIGHTS);
            // Deep Anti-Surfer Real-Wave DC (retains full 35-round real-bullet history, REAL bullets ONLY!)
            this.antiSurfDC = new DynamicClusterer(3200, 0.98, 75.0, DynamicClusterer.ANTISURF_WEIGHTS);
            // High-SNR 14-feature Anti-Surfer Real-Wave DC (medium-fast real-bullet pool!)
            this.compactAS = new DynamicClusterer(900, 0.92, 24.0, DynamicClusterer.COMPACT_AS_WEIGHTS);
            // Ultra-Fast Anti-Surfer Real-Wave DC (rapid adaptation to dynamic wave surfers!)
            this.fastSurfDC = new DynamicClusterer(220, 0.85, 12.0, DynamicClusterer.MICRO_SURF_WEIGHTS);
            // Virtuality- & didHit-Aware Exact-Interval Sweep-Line Anti-Surfer using full 23-feat ANTISURF_WEIGHTS!
            this.sweepVirtAS = new DynamicClusterer(3200, 0.96, 55.0, DynamicClusterer.ANTISURF_WEIGHTS, 4.5, 2.2);
            // Play-It-Forward Pattern Matcher + 1v1 10-feat DC-PIF/AS-PIF + Melee 2D DC-PIF
            this.pifMatcher = new PatternMatcher();
            this.dcPif1v1 = new DcPif1v1();
            this.meleePif = new MeleePifGun();

            // Multi-Scale 1v1 Surfing AI (multi-segmented VCS + high-SNR compact + fast-decay + 23-feat NN/DC + Dual-Window Flattener)
            this.surfNN = new ResidualMLP(NUM_FEATURES, 28, 20, NUM_BINS, 0.014, 0.80, 1.5e-4, seed ^ 0xAA55);
            this.surfDC = new DynamicClusterer(500, 0.92, 24.0, DynamicClusterer.MAIN_WEIGHTS);
            this.compactSurfDC = new DynamicClusterer(500, 0.93, 22.0, DynamicClusterer.MICRO_SURF_WEIGHTS);
            this.fastSurfHitDC = new DynamicClusterer(140, 0.78, 7.0, DynamicClusterer.MICRO_SURF_WEIGHTS);
            this.flattenerDC = new DynamicClusterer(1200, 0.95, 32.0, DynamicClusterer.MICRO_SURF_WEIGHTS);
            this.fastFlattenerDC = new DynamicClusterer(260, 0.82, 12.0, DynamicClusterer.MICRO_SURF_WEIGHTS);
            this.meleeSurfDC = new DynamicClusterer(600, 0.94, 24.0, DynamicClusterer.MAIN_WEIGHTS);

            Arrays.fill(allVG, 0.13);
            Arrays.fill(realVgScore, 0.18);
            Arrays.fill(realVgWeight, 1.0);
            Arrays.fill(fastRealVgScore, 0.18);
            Arrays.fill(fastRealVgWeight, 1.0);
            allVG[G_CIRC] = 0.22; // Instant Shot-#1 cold-start prior (only until 8 real waves!)
            allVG[G_ENSEMBLE] = 0.19;
        }

        double getRollingHitRate() {
            if (realShots < 4) return 0.25;
            return (double) realHits / realShots;
        }

        double getBlendedMyHitRate() {
            double life = getRollingHitRate();
            if (recentShotWeight < 4.0) return life;
            double recent = clamp(recentHitSum / Math.max(1.0, recentShotWeight), 0.02, 0.90);
            return 0.50 * life + 0.50 * recent;
        }

        GunPrediction predictGun(
                double[] features, double[] pPIF, double[] pAsPIF,
                double pifContGf, double asPifContGf,
                double[] pCirc, double[] pGlobalMelee, double halfBotGF,
                double originX, double originY, double dist,
                double absBearing, int orbitDir, double meaFwd, double meaRev,
                Rectangle2D.Double fieldRect, boolean isMelee
        ) {
            // Sharper KDE bandwidth avoids double-blurring with pickOptimalGF's exact bot-width window!
            double bw = Math.max(0.036, halfBotGF * 0.72);
            int kMain = (int) clamp(Math.round(Math.sqrt(mainGunDC.count) * 1.45), 5, 44);
            int kAnti = (int) clamp(antiSurfDC.count / 3, 6, 40);
            int kComp = (int) clamp(compactAS.count / 4, 5, 24);
            int kFast = (int) clamp(fastSurfDC.count / 4, 4, 14);

            double[] pMainNN = mainGunNN.predict(features);
            if (isMelee && pGlobalMelee != null && mainGunNN.trainSteps < 30) {
                double gW = clamp(1.0 - mainGunNN.trainSteps / 30.0, 0.0, 0.65);
                for (int b = 0; b < NUM_BINS; b++) {
                    pMainNN[b] = (1.0 - gW) * pMainNN[b] + gW * pGlobalMelee[b];
                }
            }
            double[] pMainDC = (mainGunDC.count >= 3) ? mainGunDC.predict(features, kMain, bw) : pCirc;
            double[] pAntiNN = (antiSurfNN.trainSteps >= 4) ? antiSurfNN.predict(features) : pMainNN;
            double[] pAntiDC = (antiSurfDC.count >= 4) ? antiSurfDC.predict(features, kAnti, bw * 1.02) : pMainDC;
            double[] pCompAS = (compactAS.count >= 4) ? compactAS.predict(features, kComp, bw * 1.00) : pMainDC;
            double[] pFastAS = (fastSurfDC.count >= 3) ? fastSurfDC.predict(features, kFast, bw * 1.02) : pCompAS;
            int kSweep = (int) clamp(Math.round(sweepVirtAS.count / 5.0), 8, 90);
            double[] pSweepAS = (sweepVirtAS.count >= 8) ? sweepVirtAS.predict(features, kSweep, bw * 1.00) : pCompAS;

            // Low-variance REAL-wave VG score (prevents both lucky-hit Circ lock-in and 6-shot thrashing!)
            double[] vg = new double[NUM_GUNS];
            if (realWavesEvaluated >= 8) {
                for (int g = 0; g < NUM_GUNS; g++) {
                    double rSlow = realVgScore[g] / Math.max(1e-6, realVgWeight[g]);
                    double rFast = fastRealVgScore[g] / Math.max(1e-6, fastRealVgWeight[g]);
                    vg[g] = 0.72 * rSlow + 0.28 * rFast;
                }
            } else {
                System.arraycopy(allVG, 0, vg, 0, NUM_GUNS);
            }

            // Detect Wave Surfers cleanly using both MainDC VG and overall real hit rate!
            double mainDcRealRate = realVgScore[G_MAIN_DC] / Math.max(1e-6, realVgWeight[G_MAIN_DC]);
            boolean surferDetected = (!isMelee) && realWavesEvaluated >= 12
                    && (mainDcRealRate < 0.165 || getBlendedMyHitRate() < 0.155);
            double asBoost = surferDetected ? 1.45 : 1.0;

            double nnMat = clamp(mainGunNN.trainSteps / 16.0, isMelee && pGlobalMelee != null ? 0.5 : 0.12, 1.0);
            double dcMat = clamp(mainGunDC.count / 10.0, 0.05, 1.0);
            double antiMat = clamp(antiSurfDC.count / 5.0, 0.05, 1.0);
            double pifMat = (dcPif1v1.count >= 16 || pifMatcher.count >= 40) ? 1.0 : 0.04;
            double asPifMat = (dcPif1v1.realFireCount >= 6) ? 1.0 : 0.04;

            double w0 = Math.pow(vg[G_MAIN_NN] + 0.02, 2.7) * nnMat * (surferDetected ? 0.70 : 1.0);
            double w1 = Math.pow(vg[G_MAIN_DC] + 0.02, 2.7) * dcMat * (surferDetected ? 0.65 : 1.0);
            double w2 = Math.pow(vg[G_ANTISURF_NN] + 0.02, 2.7) * antiMat * (isMelee ? 0.40 : 1.20 * asBoost);
            double w3 = Math.pow(vg[G_ANTISURF_DC] + 0.02, 2.7) * antiMat * (isMelee ? 0.40 : 1.25 * asBoost);
            double w4 = Math.pow(vg[G_COMPACT_AS] + 0.02, 2.7) * antiMat * (isMelee ? 0.45 : 1.45 * asBoost);
            double w5 = Math.pow(vg[G_FAST_SURF_DC] + 0.02, 2.7) * antiMat * (isMelee ? 0.30 : 1.35 * asBoost);
            double w6 = Math.pow(vg[G_PIF] + 0.02, 2.7) * pifMat * (isMelee ? 1.35 : (surferDetected ? 0.65 : 1.15));
            double w7 = Math.pow(vg[G_CIRC] + 0.02, 2.7) * (isMelee ? 1.15 : (surferDetected ? 0.50 : 0.90));
            double w10 = Math.pow(vg[G_AS_PIF] + 0.02, 2.7) * asPifMat * (isMelee ? 0.15 : 1.40 * asBoost);
            double sweepMat = clamp(sweepVirtAS.count / 20.0, 0.05, 1.0);
            double w11 = Math.pow(vg[G_SWEEP_AS] + 0.02, 2.7) * sweepMat * (isMelee ? 0.15 : 1.50 * asBoost);
            double wSum = Math.max(1e-9, w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w10 + w11);

            double[] pEns = new double[NUM_BINS];
            for (int b = 0; b < NUM_BINS; b++) {
                pEns[b] = (w0 * pMainNN[b] + w1 * pMainDC[b] + w2 * pAntiNN[b] + w3 * pAntiDC[b]
                        + w4 * pCompAS[b] + w5 * pFastAS[b] + w6 * pPIF[b] + w7 * pCirc[b]
                        + w10 * pAsPIF[b] + w11 * pSweepAS[b]) / wSum;
            }

            // Pure Real-Bullet Anti-Surfer Ensemble (AntiNN + AntiDC + CompAS + FastAS + AS-PIF + SweepAS)
            double waSum = Math.max(1e-9, w2 + w3 + w4 + w5 + w10 + w11);
            double[] pAntiEns = new double[NUM_BINS];
            for (int b = 0; b < NUM_BINS; b++) {
                pAntiEns[b] = (w2 * pAntiNN[b] + w3 * pAntiDC[b] + w4 * pCompAS[b] + w5 * pFastAS[b]
                        + w10 * pAsPIF[b] + w11 * pSweepAS[b]) / waSum;
            }

            double[][] allProbs = {
                    pMainNN, pMainDC, pAntiNN, pAntiDC, pCompAS, pFastAS, pPIF, pCirc, pAntiEns, pEns, pAsPIF, pSweepAS
            };

            // Pick the winning gun by low-variance real-wave VG accuracy
            int bestGun = surferDetected && antiSurfDC.count >= 5 ? G_ANTISURF_ENS : G_ENSEMBLE;
            double bestScore = vg[bestGun];
            for (int g = 0; g < NUM_GUNS; g++) {
                if (g == G_MAIN_NN && mainGunNN.trainSteps < 14) continue;
                if (g == G_MAIN_DC && mainGunDC.count < 10) continue;
                if (g == G_ANTISURF_NN && antiSurfNN.trainSteps < 6) continue;
                if (g == G_ANTISURF_DC && antiSurfDC.count < 6) continue;
                if (g == G_COMPACT_AS && compactAS.count < 5) continue;
                if (g == G_FAST_SURF_DC && fastSurfDC.count < 4) continue;
                if (g == G_PIF && dcPif1v1.count < 20 && pifMatcher.count < 45) continue;
                if (g == G_AS_PIF && dcPif1v1.realFireCount < 7) continue;
                if (g == G_SWEEP_AS && sweepVirtAS.count < 14) continue;
                if (g == G_ANTISURF_ENS && antiSurfDC.count < 5) continue;
                double sc = vg[g];
                boolean eliteSurfer = surferDetected && getBlendedMyHitRate() < 0.145;
                if (surferDetected && g == G_CIRC) {
                    sc *= 0.82;
                }
                if (surferDetected && (g == G_ANTISURF_ENS || g == G_COMPACT_AS || g == G_FAST_SURF_DC
                        || g == G_ANTISURF_DC || g == G_ANTISURF_NN || g == G_AS_PIF || g == G_SWEEP_AS)) {
                    sc *= eliteSurfer ? 1.07 : 1.04;
                }
                if (sc > bestScore * 1.005) {
                    bestScore = sc;
                    bestGun = g;
                }
            }

            // Compute EXACT zero-quantization Sweep-Line / Continuous optimal GF for EVERY gun!
            GunPrediction pred = new GunPrediction();
            pred.probs = allProbs[bestGun];
            pred.activeGunName = GUN_NAMES[bestGun];
            pred.gunGFs = new double[NUM_GUNS];
            for (int g = 0; g < NUM_GUNS; g++) {
                double contGf = Double.NaN;
                if (!isMelee) {
                    if (g == G_MAIN_DC && mainGunDC.count >= 5) {
                        contGf = mainGunDC.predictSweepLineGF(features, kMain, 0.0, originX, originY, dist, absBearing, orbitDir, meaFwd, meaRev, fieldRect);
                    } else if (g == G_ANTISURF_DC && antiSurfDC.count >= 5) {
                        contGf = antiSurfDC.predictContinuousGF(features, kAnti, halfBotGF, originX, originY, dist, absBearing, orbitDir, meaFwd, meaRev, fieldRect);
                    } else if (g == G_COMPACT_AS && compactAS.count >= 5) {
                        contGf = compactAS.predictContinuousGF(features, kComp, halfBotGF, originX, originY, dist, absBearing, orbitDir, meaFwd, meaRev, fieldRect);
                    } else if (g == G_FAST_SURF_DC && fastSurfDC.count >= 4) {
                        contGf = fastSurfDC.predictContinuousGF(features, kFast, halfBotGF, originX, originY, dist, absBearing, orbitDir, meaFwd, meaRev, fieldRect);
                    } else if (g == G_SWEEP_AS && sweepVirtAS.count >= 10) {
                        contGf = sweepVirtAS.predictSweepLineGF(features, kSweep, 0.0, originX, originY, dist, absBearing, orbitDir, meaFwd, meaRev, fieldRect);
                    } else if (g == G_ANTISURF_ENS && antiSurfDC.count >= 5) {
                        // Neuro-Symbolic Multi-Scale Anti-Surfer Super-Gun: pools AntiDC + CompAS + FastAS + SweepAS modulated by AntiNN!
                        double[] poolGfs = new double[130];
                        double[] poolWs = new double[130];
                        int m = 0;
                        m = antiSurfDC.appendKdeSamples(features, Math.min(50, kAnti), 2.30, poolGfs, poolWs, m);
                        m = compactAS.appendKdeSamples(features, Math.min(26, kComp), 1.50, poolGfs, poolWs, m);
                        m = fastSurfDC.appendKdeSamples(features, Math.min(14, kFast), 1.05, poolGfs, poolWs, m);
                        if (sweepVirtAS.count >= 12) {
                            m = sweepVirtAS.appendKdeSamples(features, Math.min(28, kSweep), 1.35, poolGfs, poolWs, m);
                        }
                        if (antiSurfNN.trainSteps >= 10 && m >= 3) {
                            double maxNn = 1e-6;
                            for (double pv : pAntiNN) if (pv > maxNn) maxNn = pv;
                            for (int i = 0; i < m; i++) {
                                double nnNorm = pAntiNN[gfToBin(poolGfs[i])] / maxNn;
                                poolWs[i] *= (0.68 + 0.32 * nnNorm);
                            }
                        }
                        if (m >= 3) {
                            contGf = peakContinuousKde(poolGfs, poolWs, m, Math.max(0.052, halfBotGF * 1.15),
                                    originX, originY, dist, absBearing, orbitDir, meaFwd, meaRev, fieldRect);
                        }
                    } else if (g == G_ENSEMBLE && mainGunDC.count >= 8) {
                        // Zero-quantization pooled Main + AntiSurfer continuous KDE
                        double[] poolGfs = new double[100];
                        double[] poolWs = new double[100];
                        int m = 0;
                        m = mainGunDC.appendKdeSamples(features, Math.min(40, kMain), 1.20, poolGfs, poolWs, m);
                        if (antiSurfDC.count >= 5) {
                            m = antiSurfDC.appendKdeSamples(features, Math.min(36, kAnti), 1.85, poolGfs, poolWs, m);
                        }
                        if (compactAS.count >= 5) {
                            m = compactAS.appendKdeSamples(features, Math.min(20, kComp), 1.45, poolGfs, poolWs, m);
                        }
                        if (m >= 3) {
                            contGf = peakContinuousKde(poolGfs, poolWs, m, Math.max(0.052, halfBotGF * 1.15),
                                    originX, originY, dist, absBearing, orbitDir, meaFwd, meaRev, fieldRect);
                        }
                    } else if (g == G_PIF) {
                        contGf = pifContGf;
                    } else if (g == G_AS_PIF) {
                        contGf = asPifContGf;
                    }
                }
                pred.gunGFs[g] = Double.isNaN(contGf)
                        ? pickOptimalGF(allProbs[g], halfBotGF, originX, originY, dist, absBearing, orbitDir, meaFwd, meaRev, fieldRect)
                        : contGf;
            }
            pred.bestGF = pred.gunGFs[bestGun];
            return pred;
        }

        void trainGunWave(GunWave gw, double hitMinGF, double hitMaxGF) {
            double hitCenter = 0.5 * (hitMinGF + hitMaxGF);
            double hitHalf = Math.max(0.03, 0.5 * (hitMaxGF - hitMinGF));

            // In Melee, train ONLY mainGunNN (used by Melee DC-PIF+NN) — NEVER pollute 1v1 Virtual Guns or Anti-Surfer DCs!
            if (gw.isMelee) {
                double wMelee = gw.isReal ? 1.3 : 0.55;
                mainGunNN.trainSample(gw.features, hitCenter, hitHalf, wMelee, gw.isReal ? 5 : 2);
                return;
            }

            // Update Virtual Gun accuracies:
            // allVG uses exact+near-miss for fast Round 1 warmup; realVG uses stable weight-normalized exact hits (decay 0.990/0.965)!
            double allDecay = gw.isReal ? 0.89 : 0.955;
            for (int g = 0; g < NUM_GUNS; g++) {
                double aimGF = gw.gunGFs[g];
                double exactHit = (aimGF >= hitMinGF && aimGF <= hitMaxGF) ? 1.0 : 0.0;
                double distToInt = (exactHit > 0.5) ? 0.0 : Math.min(Math.abs(aimGF - hitMinGF), Math.abs(aimGF - hitMaxGF));
                double nearMiss = Math.exp(-(distToInt * distToInt) / (2.0 * 0.065 * 0.065));
                double softScore = 0.82 * exactHit + 0.18 * nearMiss;
                allVG[g] = allDecay * allVG[g] + (1.0 - allDecay) * softScore;
                if (gw.isReal) {
                    // Low-variance real-wave VG scoring (0.85 exact + 0.15 tight near-miss, prevents sparse binomial thrashing!)
                    double realHitScore = 0.85 * exactHit + 0.15 * nearMiss;
                    realVgScore[g] = realVgScore[g] * 0.985 + realHitScore;
                    realVgWeight[g] = realVgWeight[g] * 0.985 + 1.0;
                    fastRealVgScore[g] = fastRealVgScore[g] * 0.945 + realHitScore;
                    fastRealVgWeight[g] = fastRealVgWeight[g] * 0.945 + 1.0;
                }
            }
            if (gw.isReal) {
                realWavesEvaluated++;
            }

            // Main Gun NN & DC train on all waves with EXACT [hitMinGF, hitMaxGF] intervals!
            double wMain = gw.isReal ? 1.6 : 0.65;
            double dhVal = gw.didHit ? 1.0 : 0.0;
            mainGunNN.trainSample(gw.features, hitCenter, hitHalf, wMain, gw.isReal ? 7 : 3);
            mainGunDC.addRange(gw.features, hitMinGF, hitMaxGF, gw.virtuality, dhVal, wMain);
            // SweepAS trains strictly on REAL bullets + near-real waves (virtuality <= 0.6) — zero mid-cooldown surfer pollution!
            if (gw.isReal || gw.virtuality <= 0.61) {
                sweepVirtAS.addRange(gw.features, hitMinGF, hitMaxGF, gw.virtuality, dhVal, gw.isReal ? 2.0 : 0.65);
            }

            // Pure Real-Bullet Anti-Surfer NN & DCs train EXCLUSIVELY on REAL bullets (zero virtual-wave contamination!)
            if (gw.isReal) {
                lastRealExactGf = hitCenter;
                antiSurfNN.trainSample(gw.features, hitCenter, hitHalf, 1.5, 7);
                antiSurfDC.addRange(gw.features, hitMinGF, hitMaxGF, 0.0, dhVal, 1.0);
                compactAS.addRange(gw.features, hitMinGF, hitMaxGF, 0.0, dhVal, 1.0);
                fastSurfDC.addRange(gw.features, hitMinGF, hitMaxGF, 0.0, dhVal, 1.0);
            }
        }

        double getEffectiveEnemyHitRate() {
            double lifetime = (surfWavesSeen >= 14) ? ((double) surfHits / surfWavesSeen) : 0.0;
            double recent = (surfWavesSeen >= 10) ? rollingEnemyHitRate : 0.0;
            return Math.max(lifetime, recent);
        }

        double getSmoothedEnemyHitRate() {
            double obsHr = (surfWavesSeen > 0)
                    ? (0.50 * ((double) surfHits / surfWavesSeen) + 0.50 * rollingEnemyHitRate)
                    : 0.12;
            double obsW = Math.min(surfWavesSeen, 40.0);
            return clamp((0.12 * 5.0 + obsHr * obsW) / (5.0 + obsW), 0.02, 0.55);
        }

        private static double[] computeSurfM0Analytical(double linGF, double circGF, double bw) {
            double[] out = new double[NUM_BINS];
            double invTwoVar = 1.0 / (2.0 * Math.max(0.055, bw) * Math.max(0.055, bw));
            double sum = 0.0;
            for (int b = 0; b < NUM_BINS; b++) {
                double gf = binToGF(b);
                double dL = gf - linGF;
                double dC = gf - circGF;
                double v = 0.45 * Math.exp(-(gf * gf) * invTwoVar)
                        + 0.30 * Math.exp(-(dL * dL) * invTwoVar)
                        + 0.25 * Math.exp(-(dC * dC) * invTwoVar);
                out[b] = v;
                sum += v;
            }
            if (sum > 1e-12) {
                for (int b = 0; b < NUM_BINS; b++) out[b] /= sum;
            }
            return out;
        }

        private static int segLat4(double[] f) {
            double v = f[2];
            return (v < 0.25) ? 0 : (v < 0.55) ? 1 : (v < 0.85) ? 2 : 3;
        }

        private static int segLat3(double[] f) {
            double v = f[2];
            return (v < 0.30) ? 0 : (v < 0.72) ? 1 : 2;
        }

        private static int segAccel3(double[] f) {
            double a = f[4];
            return (a < -0.15) ? 0 : (a <= 0.15) ? 1 : 2;
        }

        private static int segBft4(double[] f) {
            double b = f[1];
            return (b < 0.25) ? 0 : (b < 0.50) ? 1 : (b < 0.80) ? 2 : 3;
        }

        private static int segWall3(double[] f) {
            double w = f[7];
            return (w < 0.45) ? 0 : (w < 0.90) ? 1 : 2;
        }

        private static int segTimer3(double v) {
            return (v < 0.25) ? 0 : (v < 0.70) ? 1 : 2;
        }

        private static void updateVcsArray(double[] arr, int hitBin, double decay, double weight, double kernelOffset) {
            for (int b = 0; b < NUM_BINS; b++) {
                double d = b - hitBin;
                arr[b] = arr[b] * decay + weight / (d * d + kernelOffset);
            }
        }

        private static void addNormalizedVcs(double[] acc, double[] src, double weight) {
            double s = 0.0;
            for (int b = 0; b < NUM_BINS; b++) s += src[b];
            if (s <= 1e-9) return;
            double inv = weight / s;
            for (int b = 0; b < NUM_BINS; b++) acc[b] += src[b] * inv;
        }

        private double[] predictVcsSurf(double[] f) {
            double[] out = new double[NUM_BINS];
            addNormalizedVcs(out, vcsSurf0, 0.14);
            addNormalizedVcs(out, vcsSurf1[segLat4(f)][segAccel3(f)], 0.24);
            addNormalizedVcs(out, vcsSurf2[segBft4(f)][segWall3(f)], 0.22);
            addNormalizedVcs(out, vcsSurf3[segLat3(f)][segAccel3(f)][segWall3(f)], 0.24);
            addNormalizedVcs(out, vcsSurf4[segTimer3(f[11])][segTimer3(f[18])], 0.16);
            double sum = 0.0;
            for (int b = 0; b < NUM_BINS; b++) sum += out[b];
            if (sum > 1e-12) {
                for (int b = 0; b < NUM_BINS; b++) out[b] /= sum;
            } else {
                Arrays.fill(out, 1.0 / NUM_BINS);
            }
            return out;
        }

        private double[] predictVcsFlattener(double[] f) {
            double[] out = new double[NUM_BINS];
            addNormalizedVcs(out, vcsFlat0, 0.18);
            addNormalizedVcs(out, vcsFlat1[segLat4(f)][segWall3(f)], 0.30);
            addNormalizedVcs(out, vcsFlat2[segBft4(f)][segAccel3(f)], 0.28);
            addNormalizedVcs(out, vcsFlat3[segLat4(f)][segTimer3(f[18])], 0.24);
            double sum = 0.0;
            for (int b = 0; b < NUM_BINS; b++) sum += out[b];
            if (sum > 1e-12) {
                for (int b = 0; b < NUM_BINS; b++) out[b] /= sum;
            } else {
                Arrays.fill(out, 1.0 / NUM_BINS);
            }
            return out;
        }

        private double[] computeSurfM1Compact(double[] features, double bw) {
            int kComp = (int) clamp(compactSurfDC.count / 3, 4, 28);
            int kFast = (int) clamp(fastSurfHitDC.count / 2, 3, 16);
            double[] pComp = compactSurfDC.predict(features, kComp, bw);
            double[] pFast = fastSurfHitDC.predict(features, kFast, bw * 1.05);
            double fastW = (surfHits >= 2) ? 0.40 : 0.25;
            double[] out = new double[NUM_BINS];
            for (int b = 0; b < NUM_BINS; b++) {
                out[b] = (1.0 - fastW) * pComp[b] + fastW * pFast[b];
            }
            return out;
        }

        private double[] computeSurfM2FullNN(double[] features, double bw) {
            int kFull = (int) clamp(Math.round(Math.sqrt(surfDC.count) * 1.4), 4, 22);
            double[] pFull = surfDC.predict(features, kFull, bw * 1.05);
            double[] pNN = surfNN.predict(features);
            double nnW = clamp(surfHits / 18.0, 0.22, 0.50);
            double[] out = new double[NUM_BINS];
            for (int b = 0; b < NUM_BINS; b++) out[b] = (1.0 - nnW) * pFull[b] + nnW * pNN[b];
            return out;
        }

        private double[] computeSurfM3Flattener(double[] features, double bw) {
            int kFlat = (int) clamp(flattenerDC.count / 3, 6, 56);
            int kFastF = (int) clamp(fastFlattenerDC.count / 4, 4, 20);
            double[] pFlat = flattenerDC.predict(features, kFlat, bw * 1.10);
            double[] pFastF = (fastFlattenerDC.count >= 6) ? fastFlattenerDC.predict(features, kFastF, bw * 1.15) : pFlat;
            double[] pVcsF = (vcsFlatVisits >= 6) ? predictVcsFlattener(features) : pFlat;
            double[] out = new double[NUM_BINS];
            for (int b = 0; b < NUM_BINS; b++) {
                double pDc = 0.65 * pFlat[b] + 0.35 * pFastF[b];
                out[b] = 0.35 * pVcsF[b] + 0.65 * pDc;
            }
            return out;
        }

        private static double bandMass(double[] dist, double hitGF, double halfBotGF) {
            int lo = gfToBin(clamp(hitGF - halfBotGF, -1.0, 1.0));
            int hi = gfToBin(clamp(hitGF + halfBotGF, -1.0, 1.0));
            if (lo > hi) { int t = lo; lo = hi; hi = t; }
            double s = 0.0;
            for (int b = lo; b <= hi; b++) s += dist[b];
            return s;
        }

        double[] predictSurfDanger(double[] features, double halfBotGF, double linGF, double circGF, double[] apmProbs) {
            double[] prior = new double[NUM_BINS];
            // Calibrated surfing KDE bandwidth (1.35 * bot half-width, prevents squeezing into narrow hitbox-clipping gaps)
            double bw = clamp(halfBotGF * 1.35, 0.078, 0.135);

            // Clean symmetric Head-On prior (GF = 0): avoids reversing across head-on bullets on tick 1!
            double priorSum = 0.0;
            for (int b = 0; b < NUM_BINS; b++) {
                double gf = binToGF(b);
                double v = Math.exp(-(gf * gf) / 0.030);
                prior[b] = v;
                priorSum += v;
            }
            if (priorSum > 1e-12) {
                for (int b = 0; b < NUM_BINS; b++) prior[b] /= priorSum;
            }
            if (surfHits == 0) {
                return prior;
            }

            double[] p0 = computeSurfM0Analytical(linGF, circGF, bw);
            double[] p1 = computeSurfM1Compact(features, bw);
            double[] p2 = computeSurfM2FullNN(features, bw);
            boolean flatOk = flattenerDC.count >= 10;
            double[] p3 = flatOk ? computeSurfM3Flattener(features, bw) : null;
            boolean apmOk = (apmProbs != null);
            double[] p5 = predictVcsSurf(features);

            double w0, w1, w2, w3, w4, w5;
            if (surfHits >= 3 && surfModelWeight[1] > 0.5) {
                double r0 = surfModelScore[0] / Math.max(1e-6, surfModelWeight[0]);
                double r1 = surfModelScore[1] / Math.max(1e-6, surfModelWeight[1]);
                double r2 = surfModelScore[2] / Math.max(1e-6, surfModelWeight[2]);
                double r3 = surfModelScore[3] / Math.max(1e-6, surfModelWeight[3]);
                double r4 = surfModelScore[4] / Math.max(1e-6, surfModelWeight[4]);
                double r5 = surfModelScore[5] / Math.max(1e-6, surfModelWeight[5]);
                double e0 = Math.max(0.0, r0 - 0.065);
                double e1 = Math.max(0.0, r1 - 0.065);
                double e2 = Math.max(0.0, r2 - 0.065);
                double e3 = Math.max(0.0, r3 - 0.065);
                double e4 = Math.max(0.0, r4 - 0.065);
                double e5 = Math.max(0.0, r5 - 0.065);
                double fullRamp = clamp(surfHits / 8.0, 0.25, 1.0);
                w0 = 0.70 * (1e-4 + e0 * e0 * e0);
                w1 = fullRamp * (1e-4 + e1 * e1 * e1);
                w2 = fullRamp * (1e-4 + e2 * e2 * e2);
                w3 = flatOk ? (1e-4 + e3 * e3 * e3) : 0.0;
                w4 = apmOk ? 0.80 * (1e-4 + e4 * e4 * e4) : 0.0;
                w5 = 1e-4 + e5 * e5 * e5;

                // Ensure Flattener (Stat + APM) ramps early & smoothly against strong Anti-Surfer / PIF guns
                double effHitRate = getEffectiveEnemyHitRate();
                if (surfWavesSeen >= 6 && effHitRate > 0.065 && flatOk) {
                    double bestHitR = Math.max(Math.max(r0, r5), Math.max(r1, r2));
                    double bestFlatR = Math.max(r3, r4);
                    double minFlat = (bestFlatR >= bestHitR)
                            ? clamp((effHitRate - 0.065) / 0.050 * 0.72, 0.0, 0.72)
                            : clamp((effHitRate - 0.070) / 0.060 * 0.56, 0.0, 0.56);
                    double nonFlat = w0 + w1 + w2 + w5;
                    double curFlat = w3 + w4;
                    if (curFlat / Math.max(1e-9, nonFlat + curFlat) < minFlat) {
                        double targetFlat = nonFlat * minFlat / Math.max(0.05, 1.0 - minFlat);
                        double boost = targetFlat - curFlat;
                        w3 += apmOk ? (0.78 * boost) : boost;
                        if (apmOk) w4 += 0.22 * boost;
                    }
                }
            } else {
                w0 = 0.14;
                w1 = 0.28;
                w2 = 0.14;
                w3 = 0.0;
                w4 = 0.0;
                w5 = 0.44; // Multi-segmented VCS leads Rounds 1-2 before k-NN warms up!
            }

            double invW = 1.0 / Math.max(1e-9, w0 + w1 + w2 + w3 + w4 + w5);
            double priorW = (surfHits == 1) ? 0.14 : 0.03;
            double[] danger = new double[NUM_BINS];
            for (int b = 0; b < NUM_BINS; b++) {
                double mix = (w0 * p0[b] + w1 * p1[b] + w2 * p2[b]
                        + (flatOk ? w3 * p3[b] : 0.0)
                        + (apmOk ? w4 * apmProbs[b] : 0.0)
                        + w5 * p5[b]) * invW;
                danger[b] = priorW * prior[b] + (1.0 - priorW) * mix;
            }
            return danger;
        }

        void recordSurfHit(EnemyWave w, double hitGF, double weight, boolean countAsRealHit) {
            // Online 6-model surfing meta-evaluation BEFORE updating models on this hit!
            if (countAsRealHit && surfHits >= 2) {
                double bw = clamp(w.halfBotGF * 1.35, 0.078, 0.135);
                double m0 = bandMass(computeSurfM0Analytical(w.linGF, w.circGF, bw), hitGF, w.halfBotGF);
                double m1 = bandMass(computeSurfM1Compact(w.features, bw), hitGF, w.halfBotGF);
                double m2 = bandMass(computeSurfM2FullNN(w.features, bw), hitGF, w.halfBotGF);
                double m3 = (flattenerDC.count >= 8)
                        ? bandMass(computeSurfM3Flattener(w.features, bw), hitGF, w.halfBotGF) : m1;
                double m4 = (w.apmProbs != null)
                        ? bandMass(w.apmProbs, hitGF, w.halfBotGF) : m1;
                double m5 = bandMass(predictVcsSurf(w.features), hitGF, w.halfBotGF);
                double[] ms = {m0, m1, m2, m3, m4, m5};
                for (int i = 0; i < 6; i++) {
                    surfModelScore[i] = surfModelScore[i] * 0.92 + ms[i];
                    surfModelWeight[i] = surfModelWeight[i] * 0.92 + 1.0;
                }
            }

            if (countAsRealHit) {
                surfHits++;
                surfWavesSeen++;
                prevSurfHitGf = hitGF;
                rollingEnemyHitRate = 0.93 * rollingEnemyHitRate + 0.07 * 1.0;
            }
            int hitBin = gfToBin(hitGF);
            double[] f = w.features;
            updateVcsArray(vcsSurf0, hitBin, 0.94, weight, 2.2);
            updateVcsArray(vcsSurf1[segLat4(f)][segAccel3(f)], hitBin, 0.91, weight, 2.2);
            updateVcsArray(vcsSurf2[segBft4(f)][segWall3(f)], hitBin, 0.89, weight, 2.2);
            updateVcsArray(vcsSurf3[segLat3(f)][segAccel3(f)][segWall3(f)], hitBin, 0.86, weight, 2.2);
            updateVcsArray(vcsSurf4[segTimer3(f[11])][segTimer3(f[18])], hitBin, 0.89, weight, 2.2);

            surfNN.trainSample(w.features, hitGF, Math.max(0.045, w.halfBotGF), weight, 6);
            surfDC.add(w.features, hitGF, weight);
            compactSurfDC.add(w.features, hitGF, weight);
            fastSurfHitDC.add(w.features, hitGF, weight);
        }

        void recordFlattenerVisit(EnemyWave w, double visitGF) {
            surfWavesSeen++;
            vcsFlatVisits++;
            rollingEnemyHitRate = 0.94 * rollingEnemyHitRate;
            int bin = gfToBin(visitGF);
            double[] f = w.features;
            updateVcsArray(vcsFlat0, bin, 0.94, 1.0, 1.0);
            updateVcsArray(vcsFlat1[segLat4(f)][segWall3(f)], bin, 0.94, 1.0, 1.0);
            updateVcsArray(vcsFlat2[segBft4(f)][segAccel3(f)], bin, 0.94, 1.0, 1.0);
            updateVcsArray(vcsFlat3[segLat4(f)][segTimer3(f[18])], bin, 0.94, 1.0, 1.0);
            flattenerDC.add(w.features, visitGF, 3.0);
            fastFlattenerDC.add(w.features, visitGF, 3.0);
        }

        void recordVirtualFlattenerVisit(EnemyWave w, double visitGF) {
            vcsFlatVisits++;
            int bin = gfToBin(visitGF);
            double[] f = w.features;
            updateVcsArray(vcsFlat0, bin, 0.985, 0.15, 1.0);
            updateVcsArray(vcsFlat1[segLat4(f)][segWall3(f)], bin, 0.985, 0.15, 1.0);
            updateVcsArray(vcsFlat2[segBft4(f)][segAccel3(f)], bin, 0.985, 0.15, 1.0);
            updateVcsArray(vcsFlat3[segLat4(f)][segTimer3(f[18])], bin, 0.985, 0.15, 1.0);
            flattenerDC.add(w.features, visitGF, 0.25);
            fastFlattenerDC.add(w.features, visitGF, 0.25);
        }

        /** Dedicated normalized probability distribution (sum == 1.0) for Multi-Wave Melee Surfing! */
        double[] predictMeleeSurfDanger(double[] features, double linGF) {
            double[] prior = new double[NUM_BINS];
            double pSum = 0.0;
            for (int b = 0; b < NUM_BINS; b++) {
                double gf = binToGF(b);
                double dLin = gf - linGF;
                double v = 0.52 * Math.exp(-(gf * gf) / 0.036) + 0.48 * Math.exp(-(dLin * dLin) / 0.045);
                prior[b] = v;
                pSum += v;
            }
            if (pSum > 1e-12) {
                for (int b = 0; b < NUM_BINS; b++) prior[b] /= pSum;
            }
            if (meleeSurfHits == 0) {
                return prior;
            }
            int k = (int) clamp(Math.round(Math.sqrt(meleeSurfDC.count) * 1.4), 4, 24);
            double[] pDC = meleeSurfDC.predict(features, k, 0.078);
            double dcW = clamp(meleeSurfHits / 4.0, 0.45, 0.88);
            double[] out = new double[NUM_BINS];
            double sum = 0.0;
            for (int b = 0; b < NUM_BINS; b++) {
                out[b] = (1.0 - dcW) * prior[b] + dcW * pDC[b];
                sum += out[b];
            }
            if (sum > 1e-12) {
                for (int b = 0; b < NUM_BINS; b++) out[b] /= sum;
            }
            return out;
        }

        double getMeleeHitRate() {
            double life = (0.22 * 6.0 + meleeHits) / (6.0 + meleeShots);
            if (meleeRecentShots < 4.0) return clamp(life, 0.04, 0.85);
            double rec = clamp(meleeRecentHits / Math.max(1.0, meleeRecentShots), 0.03, 0.85);
            return clamp(0.55 * life + 0.45 * rec, 0.04, 0.85);
        }

        void recordMeleeFlatVisit(double visitGF) {
            meleeFlatVisits++;
            int bin = gfToBin(visitGF);
            double maxV = 1e-6;
            for (int b = 0; b < NUM_BINS; b++) {
                double diff = (b - bin) / 1.8;
                meleeFlatBins[b] = meleeFlatBins[b] * 0.95 + 1.0 / (1.0 + diff * diff);
                if (meleeFlatBins[b] > maxV) maxV = meleeFlatBins[b];
            }
            meleeFlatMax = maxV;
        }

        /** Fast Hybrid Melee Wave Danger: 3 Analytical Lines (HO/Lin/Circ) + Cross-Bot Prior + 47-bin Direct-Hit GF/DC + Anti-PIF Flattener. */
        double evaluateMeleeWavePointDanger(EnemyWave w, double angNow, double d, double gf) {
            double angHW = Math.atan(30.0 / Math.max(30.0, d));
            double d0 = Utils.normalRelativeAngle(angNow - w.meleeAngHO) / Math.max(0.01, angHW);
            double d1 = Utils.normalRelativeAngle(angNow - w.meleeAngLin) / Math.max(0.01, angHW);
            double d2 = Utils.normalRelativeAngle(angNow - w.meleeAngCirc) / Math.max(0.01, angHW);
            double wSum = meleeAimW[0] + meleeAimW[1] + meleeAimW[2];
            double num = meleeAimW[0] / (1.0 + 0.656532328 * d0 * d0)
                    + meleeAimW[1] / (1.0 + 0.656532328 * d1 * d1)
                    + meleeAimW[2] / (1.0 + 0.656532328 * d2 * d2);
            if (w.hasSelfPif) {
                double d3 = Utils.normalRelativeAngle(angNow - w.meleeAngSelfPif) / Math.max(0.01, angHW);
                num += meleeAimW[3] / (1.0 + 0.656532328 * d3 * d3);
                wSum += meleeAimW[3];
            }
            double anal = num / Math.max(1e-6, wSum);

            int bin = gfToBin(gf);
            double flatProb = (meleeFlatVisits >= 10) ? (meleeFlatBins[bin] / Math.max(1e-6, meleeFlatMax)) : 0.0;
            double crossProb = (meleeCrossHits >= 4) ? (meleeCrossGfBins[bin] / Math.max(1e-6, meleeCrossGfMax)) : anal;
            if (meleeSurfHits == 0) {
                double base0 = (meleeCrossHits >= 4) ? (0.85 * anal + 0.15 * crossProb) : anal;
                return (meleeFlatVisits >= 10) ? (0.78 * base0 + 0.22 * flatProb) : base0;
            }
            double gfProb = meleeGfBins[bin] / Math.max(1e-6, meleeGfMax);
            double dcProb = (meleeSurfDC.count >= 4 && w.dangerBins != null && w.maxDangerBin > 1e-9)
                    ? (w.dangerBins[bin] / w.maxDangerBin) : gfProb;
            double learnW = clamp(meleeSurfHits / 6.0, 0.25, 0.65);
            double learned = (meleeSurfDC.count >= 4) ? (0.60 * gfProb + 0.40 * dcProb) : gfProb;
            double base = (1.0 - learnW) * anal + learnW * learned;
            double flatW = (meleeFlatVisits >= 10) ? 0.22 : 0.0;
            return (1.0 - flatW) * base + flatW * flatProb;
        }

        void recordCrossBotMeleeGf(double hitGF, double weight) {
            meleeCrossHits++;
            int hitBin = gfToBin(hitGF);
            double maxV = 1e-6;
            for (int b = 0; b < NUM_BINS; b++) {
                double diff = (b - hitBin) / 1.5;
                meleeCrossGfBins[b] = meleeCrossGfBins[b] * 0.94 + weight / (1.0 + diff * diff);
                if (meleeCrossGfBins[b] > maxV) maxV = meleeCrossGfBins[b];
            }
            meleeCrossGfMax = maxV;
        }

        void recordMeleeSurfHit(EnemyWave w, double hitGF, double hitAngle, double weight, boolean countAsRealHit) {
            if (countAsRealHit) {
                meleeSurfHits++;
            }
            double hitTol = Math.atan(28.0 / Math.max(40.0, w.distanceTraveled));
            if (Math.abs(Utils.normalRelativeAngle(hitAngle - w.meleeAngHO)) <= hitTol) meleeAimW[0] += weight;
            if (Math.abs(Utils.normalRelativeAngle(hitAngle - w.meleeAngLin)) <= hitTol) meleeAimW[1] += weight;
            if (Math.abs(Utils.normalRelativeAngle(hitAngle - w.meleeAngCirc)) <= hitTol) meleeAimW[2] += weight;
            if (w.hasSelfPif && Math.abs(Utils.normalRelativeAngle(hitAngle - w.meleeAngSelfPif)) <= hitTol * 1.15) {
                meleeAimW[3] += weight * 1.45;
            }
            int hitBin = gfToBin(hitGF);
            double maxV = 1e-6;
            for (int b = 0; b < NUM_BINS; b++) {
                double diff = (b - hitBin) / 1.6;
                meleeGfBins[b] = meleeGfBins[b] * 0.92 + weight / (1.0 + diff * diff);
                if (meleeGfBins[b] > maxV) maxV = meleeGfBins[b];
            }
            meleeGfMax = maxV;
            meleeSurfDC.add(w.features, hitGF, weight);
        }

        private static double argmaxGF(double[] p) {
            int best = MID_BIN;
            double bestVal = -1.0;
            for (int i = 0; i < p.length; i++) {
                if (p[i] > bestVal) {
                    bestVal = p[i];
                    best = i;
                }
            }
            return binToGF(best);
        }
    }

    // =========================================================================
    // STATE RING BUFFER (TRACKS FULL TEMPORAL HISTORY FOR 5/10/20/40 TICKS)
    // =========================================================================
    private static final class StateSnapshot {
        long time;
        double x, y, h, v, accel, dH, latVel, advVel;
        int orbitDir;
    }

    private static final class StateRingBuffer {
        private final StateSnapshot[] buf;
        private final int cap;
        private int head = 0;
        private int count = 0;

        StateRingBuffer(int cap) {
            this.cap = cap;
            this.buf = new StateSnapshot[cap];
            for (int i = 0; i < cap; i++) buf[i] = new StateSnapshot();
        }

        void push(long time, double x, double y, double h, double v,
                  double accel, double dH, double latVel, double advVel, int orbitDir) {
            StateSnapshot s = buf[head];
            s.time = time;
            s.x = x;
            s.y = y;
            s.h = h;
            s.v = v;
            s.accel = accel;
            s.dH = dH;
            s.latVel = latVel;
            s.advVel = advVel;
            s.orbitDir = orbitDir;
            head = (head + 1) % cap;
            if (count < cap) count++;
        }

        int size() {
            return count;
        }

        StateSnapshot getBack(int ticksBack) {
            if (ticksBack < 0 || ticksBack >= count) return null;
            int idx = (head - 1 - ticksBack + cap * 2) % cap;
            return buf[idx];
        }

        /** Euclidean displacement over the last `horizon` ticks from `offsetBack`. */
        double distanceTraveled(int offsetBack, int horizon) {
            StateSnapshot now = getBack(offsetBack);
            if (now == null) return 0.0;
            long targetTime = now.time - horizon;
            StateSnapshot best = now;
            for (int i = offsetBack + 1; i < count; i++) {
                StateSnapshot s = getBack(i);
                best = s;
                if (s.time <= targetTime) break;
            }
            return Point2D.distance(now.x, now.y, best.x, best.y);
        }

        /** Ticks elapsed since a significant velocity change (|dv| > 0.6). */
        int ticksSinceVelocityChange(int offsetBack) {
            StateSnapshot cur = getBack(offsetBack);
            if (cur == null) return 0;
            double refV = cur.v;
            for (int i = offsetBack + 1; i < count; i++) {
                StateSnapshot prev = getBack(i);
                if (Math.abs(prev.v - refV) > 0.6) {
                    return (int) Math.max(0, cur.time - prev.time);
                }
            }
            StateSnapshot oldest = getBack(count - 1);
            return (oldest != null) ? (int) Math.max(0, cur.time - oldest.time) : 0;
        }

        /** Ticks elapsed since lateral orbit direction flipped. */
        int ticksSinceDirectionChange(int offsetBack) {
            StateSnapshot cur = getBack(offsetBack);
            if (cur == null) return 0;
            int refDir = cur.orbitDir;
            for (int i = offsetBack + 1; i < count; i++) {
                StateSnapshot prev = getBack(i);
                if (prev.orbitDir != refDir) {
                    return (int) Math.max(0, cur.time - prev.time);
                }
            }
            StateSnapshot oldest = getBack(count - 1);
            return (oldest != null) ? (int) Math.max(0, cur.time - oldest.time) : 0;
        }

        /** Ticks elapsed since the robot decelerated (|v_prev| > |v_cur| + 0.3 — key Wave Surfer reaction timer!). */
        int ticksSinceDecel(int offsetBack) {
            StateSnapshot cur = getBack(offsetBack);
            if (cur == null) return 0;
            for (int i = offsetBack; i + 1 < count; i++) {
                StateSnapshot s = getBack(i);
                StateSnapshot prev = getBack(i + 1);
                if (Math.abs(prev.v) > Math.abs(s.v) + 0.3) {
                    return (int) Math.max(0, cur.time - s.time);
                }
            }
            StateSnapshot oldest = getBack(count - 1);
            return (oldest != null) ? (int) Math.max(0, cur.time - oldest.time) : 0;
        }
    }

    // =========================================================================
    // DATA STRUCTURES
    // =========================================================================
    private static final class EnemyState {
        final String name;
        double x, y, prevX, prevY;
        double heading, dHeading, velocity, energy = 100.0;
        double distance, absBearing;
        double estGunHeat = 3.0;
        double pendingEnergyGain = 0.0;
        double pendingEnergyLoss = 0.0;
        double myDamageDealt = 0.0;
        double otherThreat = 0.0;
        double minOtherDist = 1000.0;
        double aggroBoost = 0.0;
        int lastOrbitDir = 1;
        int lastMoveDir = 1;
        long lastScanTime = -1;
        boolean alive = true;
        final StateRingBuffer history = new StateRingBuffer(HISTORY_SIZE);

        EnemyState(String name) {
            this.name = name;
        }
    }

    private static final class EnemyWave {
        String ownerName;
        double fireX, fireY;
        long fireTime;
        double bulletPower, bulletSpeed;
        double bulletDamage = 4.0;
        double scanGap = 1.0;
        double meleeAngHO = 0.0, meleeAngLin = 0.0, meleeAngCirc = 0.0;
        double meleeAngSelfPif = 0.0;
        boolean hasSelfPif = false;
        boolean matchedOtherHit = false;
        double directAngle, maxEscapeAngle;
        double meaFwd = 0.5, meaRev = 0.5, halfBotGF = 0.06;
        int orbitDir;
        double distanceTraveled;
        double meleeTargetLikelihood = 1.0;
        double meleeLinGF = 0.0;
        double linGF = 0.0, circGF = 0.0;
        double[] apmProbs = null;
        double passedMinGF = 1.0, passedMaxGF = -1.0;
        boolean hasPassed = false;
        boolean isMeleeWave = false;
        boolean flattenerLogged = false;
        double[] features;
        double[] dangerBins;
        double maxDangerBin = 0.05;
        final double[] dangerPrefix = new double[NUM_BINS + 1];
        boolean prefixReady = false;
        int otherTargetCount = 0;
        final double[] otherTargetAngles = new double[5];
        final double[] otherTargetWeights = new double[5];
        final double[] otherTargetDists = new double[5];
        final List<double[]> shadows = new ArrayList<>();
        static final int SHADOW_BINS = 180;
        double[] shadowBins = null;
        int snapCount = 0;
        final String[] snapName = new String[10];
        final double[] snapX = new double[10];
        final double[] snapY = new double[10];
        final double[] snapH = new double[10];
        final double[] snapV = new double[10];

        void initShadows() {
            if (shadowBins == null) {
                shadowBins = new double[SHADOW_BINS];
            }
            Arrays.fill(shadowBins, 1.0);
        }

        void markShadow(double angleRad, double widthRad) {
            if (shadowBins == null || widthRad <= 0.0) return;
            double loD = Utils.normalAbsoluteAngle(angleRad - 0.5 * widthRad) * (SHADOW_BINS / (2.0 * Math.PI));
            double hiD = Utils.normalAbsoluteAngle(angleRad + 0.5 * widthRad) * (SHADOW_BINS / (2.0 * Math.PI));
            int lo = ((int) Math.floor(loD) % SHADOW_BINS + SHADOW_BINS) % SHADOW_BINS;
            int hi = ((int) Math.ceil(hiD) % SHADOW_BINS + SHADOW_BINS) % SHADOW_BINS;
            int count = (hi >= lo) ? (hi - lo) : (SHADOW_BINS - lo + hi);
            if (count > SHADOW_BINS / 3) return;
            for (int k = 0; k <= count; k++) {
                shadowBins[(lo + k) % SHADOW_BINS] = 0.0;
            }
        }

        double getShadowMult(double angleRad) {
            if (shadowBins == null) return 1.0;
            int idx = ((int) Math.round(Utils.normalAbsoluteAngle(angleRad) * (SHADOW_BINS / (2.0 * Math.PI))) % SHADOW_BINS + SHADOW_BINS) % SHADOW_BINS;
            return 0.08 + 0.92 * shadowBins[idx];
        }
    }

    private static final class GunWave {
        String targetName;
        Bullet bullet;
        double fireX, fireY;
        double targetInitX, targetInitY;
        long spawnTick;
        long fireTime;
        boolean originLocked;
        double bulletPower, bulletSpeed;
        double directAngle, meaFwd, meaRev;
        int orbitDir;
        double[] features;
        boolean isReal;
        boolean isMelee;
        boolean didHit = false;
        double virtuality = 0.0;
        double[] gunGFs;
        double hitMinGF = 1.0;
        double hitMaxGF = -1.0;
        boolean hasIntersected = false;
    }

    private static final class GunPrediction {
        double[] probs;
        String activeGunName;
        double[] gunGFs;
        double bestGF;
    }

    private static final class SimState {
        double x, y, heading, velocity;
        long time;

        SimState(double x, double y, double heading, double velocity, long time) {
            this.x = x;
            this.y = y;
            this.heading = heading;
            this.velocity = velocity;
            this.time = time;
        }

        SimState copy() {
            return new SimState(x, y, heading, velocity, time);
        }
    }

    private static final class SimResult {
        final double danger;
        final List<Point2D.Double> path;
        final SimState endState;

        SimResult(double danger, List<Point2D.Double> path, SimState endState) {
            this.danger = danger;
            this.path = path;
            this.endState = endState;
        }
    }

    private static final class MeleeLegResult {
        final double goalX, goalY;
        double score;
        final SimState endState;
        final int clearedMask;
        final double[] waveScoredDanger;
        final List<Point2D.Double> path;

        MeleeLegResult(double goalX, double goalY, double score, SimState endState, int clearedMask,
                       double[] waveScoredDanger, List<Point2D.Double> path) {
            this.goalX = goalX;
            this.goalY = goalY;
            this.score = score;
            this.endState = endState;
            this.clearedMask = clearedMask;
            this.waveScoredDanger = waveScoredDanger;
            this.path = path;
        }
    }

    private static final class MrmPoint {
        final double x, y, risk;

        MrmPoint(double x, double y, double risk) {
            this.x = x;
            this.y = y;
            this.risk = risk;
        }
    }

    // =========================================================================
    // UTILITY MATH
    // =========================================================================
    private static double absoluteBearing(double x1, double y1, double x2, double y2) {
        return Math.atan2(x2 - x1, y2 - y1);
    }

    private static double clamp(double v, double lo, double hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    private static int gfToBin(double gf) {
        int b = (int) Math.round(((clamp(gf, -1.0, 1.0) + 1.0) * 0.5) * (NUM_BINS - 1));
        return Math.max(0, Math.min(NUM_BINS - 1, b));
    }

    private static double binToGF(int bin) {
        return ((double) bin / (NUM_BINS - 1)) * 2.0 - 1.0;
    }

    /** Asymmetric PreciseMEA conversion: signed angular offset -> GuessFactor in [-1, +1]. */
    private static double offsetToGF(double offset, int orbitDir, double meaFwd, double meaRev) {
        double signed = offset * orbitDir;
        double mea = (signed >= 0.0) ? Math.max(0.06, meaFwd) : Math.max(0.06, meaRev);
        return clamp(signed / mea, -1.0, 1.0);
    }

    /** Asymmetric PreciseMEA conversion: GuessFactor in [-1, +1] -> absolute aim angle. */
    private static double gfToAngle(double directAngle, int orbitDir, double gf, double meaFwd, double meaRev) {
        double mea = (gf >= 0.0) ? meaFwd : meaRev;
        return directAngle + orbitDir * gf * mea;
    }

    // =========================================================================
    // 1v1 NEURO-SWEEP + 3-WAVE GOTO PATHSURFER ENGINE (DuelEngine)
    // Combines 4-Expert Online Hedge MoE Gun (Dual-Scale SwiGLU-RMSNorm NNs +
    // Weighted-Manhattan KD-Tree Sweep-Line + Exact Circular/Linear + 64-Tick
    // Wall-Aware PIF), 151-Bin Multi-Model Wave Surfing Ensemble, Dynamic
    // Stealth Wall-Masked Surfing, Trial-and-Stop-on-Hit Bullet Shielding,
    // Energy-Gated Anti-Bullet-Shielding, Active Bullet Shadowing, and
    // Analytical Expected-Value Bullet Power Selection.
    // =========================================================================
    private static final class DuelEngine {
        private final DuelField field = new DuelField();
        private final DuelGameState gs;
        private final DuelWaveManager wm;
        private final DuelStrategy strategy;
        private final DuelScanner scanner;
        private final DuelMover mover;
        private final DuelAimer aimer;
        private final DuelShielder shielder;
        private final DuelPaths sharedPaths;

        private ScannedRobotEvent lastScanEvent;
        private Point2D.Double lastKnownEnemyPos;
        private boolean hasWon;
        private boolean hasDied;
        private int skippedTurns;

        DuelEngine(AdvancedRobot bot, DuelPaths sharedPaths) {
            field.onBattleStart(bot);
            this.sharedPaths = sharedPaths;
            gs = new DuelGameState(field);
            wm = new DuelWaveManager();
            strategy = new DuelStrategy(gs, wm, field);
            scanner = new DuelScanner(gs, field);
            mover = new DuelMover(strategy, field, sharedPaths);
            aimer = new DuelAimer(strategy, mover, field);
            shielder = new DuelShielder(gs, wm, field);
        }

        void onRoundStart(AdvancedRobot bot) {
            field.onBattleStart(bot);
            lastScanEvent = null;
            lastKnownEnemyPos = null;
            hasWon = false;
            hasDied = false;
            gs.onRoundStart(bot);
            wm.onRoundStart();
            scanner.onRoundStart(bot);
            mover.onRoundStart();
            aimer.onRoundStart();
            shielder.onRoundStart();
        }

        /** Seamless mid-round entry from Melee when 1 opponent remains: clean histories, enemy gunHeat, airborne waves, and fail-safe radar lock! */
        void onMidRoundStart(AdvancedRobot bot, EnemyState lastAlive, EnemyModel lastModel,
                             StateRingBuffer myMeleeHist, List<EnemyWave> meleeWaves) {
            field.onBattleStart(bot);
            lastScanEvent = null;
            hasWon = false;
            hasDied = false;
            gs.onRoundStart(bot);
            long scanAge = Math.max(0L, bot.getTime() - lastAlive.lastScanTime);
            gs.initialEnemyGunHeat = Math.max(0.0, lastAlive.estGunHeat - field.gunCoolingRate * scanAge);
            gs.midRoundInitTime = bot.getTime();
            gs.lastEnemyBulletPower = 2.0;
            gs.enemyFiredThisRound = true;
            gs.skipFirstFireDetect = true;
            wm.onRoundStart();
            mover.onRoundStart();
            aimer.onRoundStart();
            shielder.disableForBattle();
            mover.stealthDisabled = true;
            lastKnownEnemyPos = new Point2D.Double(lastAlive.x, lastAlive.y);
            aimer.midRoundEntry = true;
            aimer.meleeFallbackPif = (lastModel != null) ? lastModel.meleePif : null;
            double initP = (bot.getEnergy() < 20.0) ? Math.max(0.1, bot.getEnergy() / 8.0) : 1.9;
            aimer.bulletPower = clip(Math.min(initP, Math.max(0.1, bot.getEnergy() - 0.1)), 0.1, 3.0);

            // Seed ONLY consecutive 1-tick self history strictly BEFORE bot.getTime() (never duplicate current tick!)
            long now = bot.getTime();
            int myN = Math.min(35, myMeleeHist.size());
            long prevT = Long.MAX_VALUE;
            for (int i = 0; i < myN; i++) {
                StateSnapshot s = myMeleeHist.getBack(i);
                if (s == null) break;
                if (s.time >= now) continue;
                if (prevT != Long.MAX_VALUE && prevT - s.time != 1L) break;
                prevT = s.time;
                long age = now - s.time;
                gs.myHistory.add(new DuelBotState(
                        new Point2D.Double(s.x, s.y), s.h, s.v, bot.getEnergy(),
                        Math.max(0.0, bot.getGunHeat() + age * field.gunCoolingRate),
                        gs.myHitRate.getShots(), 0, s.time));
            }
            if (!gs.myHistory.isEmpty()) {
                gs.myState = gs.myHistory.get(0);
            }

            // Do NOT seed gs.enemyHistory with sparse melee scans (4-8 tick gaps corrupt DuelWaveWithFeatures timers/dist10/dist20!).
            // Let DuelGameState.update build exact 1-tick enemyHistory cleanly from the very first 1v1 scan.

            // Carry over any already-airborne EnemyWave fired by lastAlive, aligned to our EXACT state at ew.fireTime!
            if (meleeWaves != null && myMeleeHist.size() >= 2) {
                for (EnemyWave ew : meleeWaves) {
                    if (ew.ownerName == null || !ew.ownerName.equals(lastAlive.name)) continue;
                    double dToMe = Point2D.distance(ew.fireX, ew.fireY, bot.getX(), bot.getY());
                    double trav = (now - ew.fireTime) * ew.bulletSpeed;
                    if (trav >= dToMe + 20.0) continue;

                    // Slice myMeleeHist starting at ew.fireTime so mSub.get(0) is our exact kinematics when enemy fired!
                    List<DuelBotState> mSub = new ArrayList<>(25);
                    for (int i = 0; i < myMeleeHist.size() && mSub.size() < 25; i++) {
                        StateSnapshot s = myMeleeHist.getBack(i);
                        if (s == null) break;
                        if (s.time > ew.fireTime) continue;
                        mSub.add(new DuelBotState(
                                new Point2D.Double(s.x, s.y), s.h, s.v, bot.getEnergy(),
                                0.0, gs.myHitRate.getShots(), 0, s.time));
                    }
                    if (mSub.size() < 2) continue;
                    List<DuelBotState> eSub = new ArrayList<>(2);
                    DuelBotState fireSrc = new DuelBotState(new Point2D.Double(ew.fireX, ew.fireY),
                            lastAlive.heading, lastAlive.velocity, lastAlive.energy, 1.0,
                            gs.enemyHitRate.getShots(), ew.fireTime, ew.fireTime);
                    eSub.add(fireSrc);
                    eSub.add(fireSrc);
                    DuelMoveWave mw = new DuelMoveWave(field, wm.moveWaves, eSub, mSub,
                            clip(ew.bulletPower, 0.1, 3.0), true, false, false);
                    wm.moveWaves.add(mw);
                }
            }

            // Fail-safe infinite radar sweep toward lastAlive (NEVER finite — a finite turn can miss & freeze forever!)
            double bear = DuelGeom.absBearing(new Point2D.Double(bot.getX(), bot.getY()),
                    new Point2D.Double(lastAlive.x, lastAlive.y));
            double rt = Utils.normalRelativeAngle(bear - bot.getRadarHeadingRadians());
            scanner.radarDir = nonzeroSign(rt);
            scanner.reversals = 0;
            scanner.hasScanned = false;
            bot.setTurnRadarRightRadians(scanner.radarDir * Double.POSITIVE_INFINITY);
            bot.setTurnGunRightRadians(Utils.normalRelativeAngle(bear - bot.getGunHeadingRadians()));
        }

        void doTurn(AdvancedRobot bot) {
            if (hasDied) {
                return;
            }
            if (lastScanEvent == null) {
                bot.setTurnRadarRightRadians(scanner.radarDir * Double.POSITIVE_INFINITY);
                // During Melee -> 1v1 handoff, never freeze motionless while acquiring first 1v1 scan!
                if (lastKnownEnemyPos != null) {
                    Point2D.Double cur = new Point2D.Double(bot.getX(), bot.getY());
                    double bear = DuelGeom.absBearing(cur, lastKnownEnemyPos);
                    double desired = field.walkingStickSmooth(cur, bear + Math.PI * 0.5, 1, 1, 140.0, 22.0);
                    double turn = Utils.normalRelativeAngle(desired - bot.getHeadingRadians());
                    double dir = 1.0;
                    if (Math.abs(turn) > Math.PI * 0.5) {
                        turn = Utils.normalRelativeAngle(turn + Math.PI);
                        dir = -1.0;
                    }
                    bot.setMaxVelocity(8.0);
                    bot.setTurnRightRadians(turn);
                    bot.setAhead(120.0 * dir);
                    bot.setTurnGunRightRadians(Utils.normalRelativeAngle(bear - bot.getGunHeadingRadians()));
                }
                return;
            }
            if (bot.getOthers() == 0) {
                if (!hasWon) {
                    hasWon = true;
                    gs.onRoundEnd(true);
                    mover.onRoundEnd(true);
                }
            }
            if (lastScanEvent.getTime() == bot.getTime()) {
                gs.update(bot, lastScanEvent);
                scanner.scan(bot);
            } else {
                gs.updateWithoutScan(bot);
                scanner.search(bot);
            }
            strategy.strategize(bot);
            if (shielder.stepControl(bot, strategy, aimer.midRoundEntry, mover)) {
                shielder.shield(bot);
            } else {
                mover.move(bot);
                aimer.aim(bot);
            }
        }

        void onScannedRobot(ScannedRobotEvent e) {
            lastScanEvent = e;
        }

        void onBulletHit(BulletHitEvent e, AdvancedRobot bot) {
            gs.onBulletHit(e);
            aimer.onBulletHit(e);
        }

        void onHitByBullet(HitByBulletEvent e, AdvancedRobot bot) {
            gs.onHitByBullet(e);
            if (shielder.isActive()) {
                boolean wasTrial = (shielder.state == DuelShielder.STATE_TRIAL);
                shielder.onHitByBullet(e, bot);
                if (wasTrial && !shielder.isActive()) {
                    mover.surfer.clearState();
                    gs.myHitRate.clear();
                    gs.enemyHitRate.clear();
                }
            } else {
                mover.onHitByBullet(e, bot);
            }
        }

        void onBulletHitBullet(BulletHitBulletEvent e, AdvancedRobot bot) {
            wm.onBulletHitBullet();
            if (shielder.isActive()) {
                shielder.onBulletHitBullet(e, bot);
            } else {
                mover.onBulletHitBullet(e, bot);
                aimer.onBulletHitBullet(e, bot);
            }
        }

        void onHitRobot(HitRobotEvent e, AdvancedRobot bot) {
            gs.onHitRobot(e, bot);
            if (shielder.isActive()) {
                shielder.shieldRamHits++;
                if (shielder.shieldRamHits >= 3) {
                    shielder.disableForBattle();
                    mover.surfer.clearState();
                    gs.myHitRate.clear();
                    gs.enemyHitRate.clear();
                }
            }
        }

        void onSkippedTurn(AdvancedRobot bot) {
            gs.updateWithoutScan(bot);
            skippedTurns++;
            gs.roundSkippedTurns++;
            gs.totalSkippedTurns++;
            if (gs.roundSkippedTurns >= 6) {
                gs.cpuGuardLevel = 2;
            } else if (gs.roundSkippedTurns >= 2 || gs.totalSkippedTurns >= 6) {
                gs.cpuGuardLevel = Math.max(gs.cpuGuardLevel, 1);
            }
        }

        void onDeath() {
            hasDied = true;
            if (!hasWon) {
                gs.onRoundEnd(false);
                mover.onRoundEnd(false);
            }
        }

        void paint(Graphics2D g, AdvancedRobot bot) {
            if (gs.myState == null || gs.enemyState == null) return;
            if (shielder.isActive()) {
                shielder.paint(g);
            } else {
                mover.paint(g, bot);
                aimer.paint(g, bot);
            }
            drawHud(g, bot);
        }

        private void drawHud(Graphics2D g, AdvancedRobot bot) {
            int x = 12, y = 12, w = 285, h = 124;
            g.setColor(new Color(10, 14, 28, 180));
            g.fillRoundRect(x, y, w, h, 8, 8);
            g.setColor(new Color(0, 210, 255, 190));
            g.setStroke(new BasicStroke(1.2f));
            g.drawRoundRect(x, y, w, h, 8, 8);

            g.setFont(new Font("Monospaced", Font.BOLD, 11));
            g.setColor(new Color(0, 255, 200));
            String hudTitle = shielder.isActive() ? "NeuroVortex | 1v1 CROSS-SHIELD"
                    : (aimer.enemyShielding
                            ? (gs.myState.energy > gs.enemyState.energy
                                    ? "NeuroVortex | ANTI-SHIELD (MIN-P)"
                                    : "NeuroVortex | ANTI-SHIELD (NOISE)")
                            : "NeuroVortex | 1v1 NEURO-SWEEP");
            g.drawString(hudTitle, x + 8, y + h - 14);

            g.setFont(new Font("Monospaced", Font.PLAIN, 10));
            g.setColor(Color.WHITE);
            String l2 = String.format("Gun:%s  MyHR:%.1f%%  EnHR:%.1f%%",
                    aimer.activeModelName(),
                    gs.myHitRate.getHitRate() * 100.0,
                    gs.enemyHitRate.getHitRate() * 100.0);
            String l3 = String.format("Pwr:%.2f  WinP:%.0f%%  Shdw:%s  Skip:%d",
                    aimer.lastBulletPower,
                    aimer.lastWinProb * 100.0,
                    aimer.isShadowing ? "ON" : "off",
                    skippedTurns);
            String l4 = String.format("SwiGLU M:%d AS:%d S:%d (L:%.2f)",
                    aimer.mainNN.trainSteps,
                    aimer.antiSurfNN.trainSteps,
                    mover.dangerEstimator.surfNN.trainSteps,
                    mover.dangerEstimator.surfNN.emaLoss);
            String l5 = String.format("MoE:%.0f%%AS  Surf:%s",
                    (1.0 - aimer.moeWeights[0]) * 100.0,
                    mover.dangerEstimator.topEstimatorSummary());
            g.drawString(l2, x + 8, y + h - 30);
            g.setColor(new Color(160, 225, 255));
            g.drawString(l3, x + 8, y + h - 46);
            g.setColor(new Color(220, 235, 255));
            g.drawString(l4, x + 8, y + h - 62);
            g.setColor(new Color(255, 215, 130));
            g.drawString(l5, x + 8, y + h - 78);

            // Win probability bar
            int bx = x + 8, by = y + 8, bw = 180, bh = 10;
            int gw = (int) Math.round(bw * clamp(aimer.lastWinProb, 0.0, 1.0));
            g.setColor(new Color(0, 220, 140, 200));
            g.fillRect(bx, by, gw, bh);
            g.setColor(new Color(255, 70, 90, 190));
            g.fillRect(bx + gw, by, bw - gw, bh);
            g.setColor(new Color(255, 255, 255, 130));
            g.drawRect(bx, by, bw, bh);
        }

        // ---------------------------------------------------------------------
        // EXACT BUCKETED MANHATTAN KD-TREE WITH O(1) CIRCULAR EVICTION
        // ---------------------------------------------------------------------
        static final class KdEntry<T> {
            final double distance;
            final T value;
            KdEntry(double distance, T value) {
                this.distance = distance;
                this.value = value;
            }
        }

        static final class KdTreeManhattan<T> {
            private static final int BUCKET_SIZE = 24;
            private final int dim;
            private final int maxSize;
            private final boolean sqrEuclid;
            private Node root;
            private int size = 0;
            private int evictions = 0;
            private int nodeCount = 1;

            private final Node[] ringLeaf;
            private final int[] ringIdx;
            private int ringHead = 0;

            private static final class Node {
                boolean isLeaf;
                double[] minB;
                double[] maxB;
                // Leaf fields
                double[][] pts;
                Object[] vals;
                int[] slots;
                int count;
                // Split fields
                int splitDim;
                double splitVal;
                Node left;
                Node right;

                Node(int dim, int cap) {
                    this.isLeaf = true;
                    this.minB = new double[dim];
                    this.maxB = new double[dim];
                    Arrays.fill(this.minB, Double.POSITIVE_INFINITY);
                    Arrays.fill(this.maxB, Double.NEGATIVE_INFINITY);
                    this.pts = new double[cap][];
                    this.vals = new Object[cap];
                    this.slots = new int[cap];
                    this.count = 0;
                }

                void expandBounds(double[] p) {
                    for (int i = 0; i < p.length; i++) {
                        double v = p[i];
                        if (v < minB[i]) minB[i] = v;
                        if (v > maxB[i]) maxB[i] = v;
                    }
                }
            }

            KdTreeManhattan(int dim, int maxSize) {
                this(dim, maxSize, false);
            }

            KdTreeManhattan(int dim, int maxSize, boolean sqrEuclid) {
                this.dim = dim;
                this.maxSize = maxSize;
                this.sqrEuclid = sqrEuclid;
                this.root = new Node(dim, BUCKET_SIZE);
                if (maxSize > 0) {
                    this.ringLeaf = new Node[maxSize];
                    this.ringIdx = new int[maxSize];
                } else {
                    this.ringLeaf = null;
                    this.ringIdx = null;
                }
            }

            int size() {
                return size;
            }

            void addPoint(double[] point, T value) {
                int slot = -1;
                if (maxSize > 0) {
                    slot = ringHead;
                    if (size >= maxSize) {
                        Node oldLeaf = ringLeaf[slot];
                        int oldIdx = ringIdx[slot];
                        if (oldLeaf != null && oldIdx >= 0 && oldIdx < oldLeaf.count) {
                            int last = oldLeaf.count - 1;
                            if (oldIdx != last) {
                                oldLeaf.pts[oldIdx] = oldLeaf.pts[last];
                                oldLeaf.vals[oldIdx] = oldLeaf.vals[last];
                                int movedSlot = oldLeaf.slots[last];
                                oldLeaf.slots[oldIdx] = movedSlot;
                                ringIdx[movedSlot] = oldIdx;
                            }
                            oldLeaf.pts[last] = null;
                            oldLeaf.vals[last] = null;
                            oldLeaf.slots[last] = -1;
                            oldLeaf.count--;
                            size--;
                            evictions++;
                        }
                        ringLeaf[slot] = null;
                        ringIdx[slot] = -1;
                    }
                    ringHead = (ringHead + 1) % maxSize;
                }
                insertNew(point, value, slot);
                if (maxSize > 0 && evictions >= maxSize) {
                    rebuild();
                }
            }

            private void insertNew(double[] point, Object value, int slot) {
                Node cur = root;
                while (!cur.isLeaf) {
                    cur.expandBounds(point);
                    if (point[cur.splitDim] <= cur.splitVal) {
                        cur = cur.left;
                    } else {
                        cur = cur.right;
                    }
                }
                cur.expandBounds(point);
                if (cur.count == cur.pts.length) {
                    if (cur.count >= BUCKET_SIZE && trySplit(cur)) {
                        Node child = (point[cur.splitDim] <= cur.splitVal) ? cur.left : cur.right;
                        child.expandBounds(point);
                        insertIntoLeaf(child, point, value, slot);
                    } else {
                        int newCap = cur.pts.length * 2;
                        cur.pts = Arrays.copyOf(cur.pts, newCap);
                        cur.vals = Arrays.copyOf(cur.vals, newCap);
                        cur.slots = Arrays.copyOf(cur.slots, newCap);
                        insertIntoLeaf(cur, point, value, slot);
                    }
                } else {
                    insertIntoLeaf(cur, point, value, slot);
                }
                size++;
            }

            private void rebuild() {
                double[][] allPts = new double[size][];
                Object[] allVals = new Object[size];
                int[] allSlots = new int[size];
                int n = 0;
                for (int s = 0; s < maxSize; s++) {
                    Node lf = ringLeaf[s];
                    int idx = ringIdx[s];
                    if (lf != null && idx >= 0 && idx < lf.count && lf.slots[idx] == s && n < allPts.length) {
                        allPts[n] = lf.pts[idx];
                        allVals[n] = lf.vals[idx];
                        allSlots[n] = s;
                        n++;
                    }
                    ringLeaf[s] = null;
                    ringIdx[s] = -1;
                }
                root = new Node(dim, BUCKET_SIZE);
                nodeCount = 1;
                evictions = 0;
                size = 0;
                for (int i = 0; i < n; i++) {
                    insertNew(allPts[i], allVals[i], allSlots[i]);
                }
            }

            private void insertIntoLeaf(Node leaf, double[] point, Object value, int slot) {
                int idx = leaf.count++;
                leaf.pts[idx] = point;
                leaf.vals[idx] = value;
                leaf.slots[idx] = slot;
                if (slot >= 0) {
                    ringLeaf[slot] = leaf;
                    ringIdx[slot] = idx;
                }
            }

            private boolean trySplit(Node leaf) {
                int bestDim = -1;
                double bestSpread = 1e-12;
                for (int d = 0; d < dim; d++) {
                    double lo = Double.POSITIVE_INFINITY, hi = Double.NEGATIVE_INFINITY;
                    for (int i = 0; i < leaf.count; i++) {
                        double v = leaf.pts[i][d];
                        if (v < lo) lo = v;
                        if (v > hi) hi = v;
                    }
                    double spread = hi - lo;
                    if (spread > bestSpread) {
                        bestSpread = spread;
                        bestDim = d;
                    }
                }
                if (bestDim < 0) return false;

                double lo = Double.POSITIVE_INFINITY, hi = Double.NEGATIVE_INFINITY;
                for (int i = 0; i < leaf.count; i++) {
                    double v = leaf.pts[i][bestDim];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                double mid = 0.5 * (lo + hi);
                int leftCount = 0;
                for (int i = 0; i < leaf.count; i++) {
                    if (leaf.pts[i][bestDim] <= mid) leftCount++;
                }
                if (leftCount == 0 || leftCount == leaf.count) return false;

                Node left = new Node(dim, Math.max(BUCKET_SIZE, leftCount + 4));
                Node right = new Node(dim, Math.max(BUCKET_SIZE, (leaf.count - leftCount) + 4));
                for (int i = 0; i < leaf.count; i++) {
                    double[] p = leaf.pts[i];
                    Object v = leaf.vals[i];
                    int s = leaf.slots[i];
                    Node dst = (p[bestDim] <= mid) ? left : right;
                    dst.expandBounds(p);
                    int idx = dst.count++;
                    dst.pts[idx] = p;
                    dst.vals[idx] = v;
                    dst.slots[idx] = s;
                    if (s >= 0) {
                        ringLeaf[s] = dst;
                        ringIdx[s] = idx;
                    }
                }
                leaf.isLeaf = false;
                leaf.splitDim = bestDim;
                leaf.splitVal = mid;
                leaf.left = left;
                leaf.right = right;
                leaf.pts = null;
                leaf.vals = null;
                leaf.slots = null;
                leaf.count = 0;
                nodeCount += 2;
                return true;
            }

            List<KdEntry<T>> nearestNeighbor(double[] target, int k) {
                if (size == 0 || k <= 0) return Collections.emptyList();
                int cap = Math.min(k, size);
                MaxHeap heap = new MaxHeap(cap);
                search(root, target, heap);
                List<KdEntry<T>> out = new ArrayList<>(heap.size);
                for (int i = 0; i < heap.size; i++) {
                    out.add(new KdEntry<>(heap.dist[i], castVal(heap.val[i])));
                }
                return out;
            }

            @SuppressWarnings("unchecked")
            private T castVal(Object o) {
                return (T) o;
            }

            private void search(Node node, double[] target, MaxHeap heap) {
                if (node.isLeaf) {
                    int n = node.count;
                    double[][] pts = node.pts;
                    Object[] vals = node.vals;
                    for (int i = 0; i < n; i++) {
                        double[] p = pts[i];
                        double d = 0.0;
                        double limit = heap.maxDist;
                        if (sqrEuclid) {
                            for (int j = 0; j < dim; j++) {
                                double diff = target[j] - p[j];
                                d += diff * diff;
                                if (d >= limit) break;
                            }
                        } else {
                            for (int j = 0; j < dim; j++) {
                                d += Math.abs(target[j] - p[j]);
                                if (d >= limit) break;
                            }
                        }
                        if (d < limit) {
                            heap.offer(d, vals[i]);
                        }
                    }
                    return;
                }
                Node nearChild, farChild;
                if (target[node.splitDim] <= node.splitVal) {
                    nearChild = node.left;
                    farChild = node.right;
                } else {
                    nearChild = node.right;
                    farChild = node.left;
                }
                if (nearChild != null) {
                    search(nearChild, target, heap);
                }
                if (farChild != null) {
                    double boxD = boxDist(target, farChild.minB, farChild.maxB, heap.maxDist);
                    if (boxD < heap.maxDist) {
                        search(farChild, target, heap);
                    }
                }
            }

            private double boxDist(double[] target, double[] minB, double[] maxB, double limit) {
                double d = 0.0;
                if (sqrEuclid) {
                    for (int i = 0; i < dim; i++) {
                        double t = target[i];
                        double diff = 0.0;
                        if (t < minB[i]) diff = minB[i] - t;
                        else if (t > maxB[i]) diff = t - maxB[i];
                        d += diff * diff;
                        if (d >= limit) return d;
                    }
                } else {
                    for (int i = 0; i < dim; i++) {
                        double t = target[i];
                        if (t < minB[i]) {
                            d += minB[i] - t;
                        } else if (t > maxB[i]) {
                            d += t - maxB[i];
                        }
                        if (d >= limit) return d;
                    }
                }
                return d;
            }

            private static final class MaxHeap {
                final double[] dist;
                final Object[] val;
                final int cap;
                int size = 0;
                double maxDist = Double.POSITIVE_INFINITY;

                MaxHeap(int cap) {
                    this.cap = cap;
                    this.dist = new double[cap];
                    this.val = new Object[cap];
                }

                void offer(double d, Object v) {
                    if (size < cap) {
                        int i = size++;
                        dist[i] = d;
                        val[i] = v;
                        siftUp(i);
                        if (size == cap) maxDist = dist[0];
                    } else if (d < dist[0]) {
                        dist[0] = d;
                        val[0] = v;
                        siftDown(0);
                        maxDist = dist[0];
                    }
                }

                private void siftUp(int i) {
                    while (i > 0) {
                        int p = (i - 1) >>> 1;
                        if (dist[i] <= dist[p]) break;
                        swap(i, p);
                        i = p;
                    }
                }

                private void siftDown(int i) {
                    while (true) {
                        int l = (i << 1) + 1;
                        if (l >= size) break;
                        int r = l + 1;
                        int largest = (r < size && dist[r] > dist[l]) ? r : l;
                        if (dist[i] >= dist[largest]) break;
                        swap(i, largest);
                        i = largest;
                    }
                }

                private void swap(int a, int b) {
                    double td = dist[a]; dist[a] = dist[b]; dist[b] = td;
                    Object tv = val[a]; val[a] = val[b]; val[b] = tv;
                }
            }
        }

        /** Exact Bucketed Squared-L2 Euclidean KD-Tree (used by MeleePifGun's 12-dim L2 feature space). */
        static final class KdTreeEuclidean<T> {
            private static final int BUCKET_SIZE = 24;
            private final int dim;
            private final int maxSize;
            private Node root;
            private int size = 0;
            private int evictions = 0;
            private int nodeCount = 1;
            private final Node[] ringLeaf;
            private final int[] ringIdx;
            private int ringHead = 0;

            private static final class Node {
                boolean isLeaf = true;
                double[] minB, maxB;
                double[][] pts;
                Object[] vals;
                int[] slots;
                int count = 0;
                int splitDim;
                double splitVal;
                Node left, right;

                Node(int dim, int cap) {
                    minB = new double[dim];
                    maxB = new double[dim];
                    Arrays.fill(minB, Double.POSITIVE_INFINITY);
                    Arrays.fill(maxB, Double.NEGATIVE_INFINITY);
                    pts = new double[cap][];
                    vals = new Object[cap];
                    slots = new int[cap];
                }

                void expandBounds(double[] p) {
                    for (int i = 0; i < p.length; i++) {
                        double v = p[i];
                        if (v < minB[i]) minB[i] = v;
                        if (v > maxB[i]) maxB[i] = v;
                    }
                }
            }

            KdTreeEuclidean(int dim, int maxSize) {
                this.dim = dim;
                this.maxSize = maxSize;
                this.root = new Node(dim, BUCKET_SIZE);
                this.ringLeaf = maxSize > 0 ? new Node[maxSize] : null;
                this.ringIdx = maxSize > 0 ? new int[maxSize] : null;
            }

            int size() { return size; }

            void addPoint(double[] point, T value) {
                int slot = -1;
                if (maxSize > 0) {
                    slot = ringHead;
                    if (size >= maxSize) {
                        Node ol = ringLeaf[slot];
                        int oi = ringIdx[slot];
                        if (ol != null && oi >= 0 && oi < ol.count) {
                            int last = ol.count - 1;
                            if (oi != last) {
                                ol.pts[oi] = ol.pts[last];
                                ol.vals[oi] = ol.vals[last];
                                int ms = ol.slots[last];
                                ol.slots[oi] = ms;
                                ringIdx[ms] = oi;
                            }
                            ol.pts[last] = null;
                            ol.vals[last] = null;
                            ol.slots[last] = -1;
                            ol.count--;
                            size--;
                            evictions++;
                        }
                        ringLeaf[slot] = null;
                        ringIdx[slot] = -1;
                    }
                    ringHead = (ringHead + 1) % maxSize;
                }
                insertNew(point, value, slot);
                if (maxSize > 0 && evictions >= maxSize) {
                    rebuild();
                }
            }

            private void insertNew(double[] point, Object value, int slot) {
                Node cur = root;
                while (!cur.isLeaf) {
                    cur.expandBounds(point);
                    cur = (point[cur.splitDim] <= cur.splitVal) ? cur.left : cur.right;
                }
                cur.expandBounds(point);
                if (cur.count == cur.pts.length) {
                    if (cur.count >= BUCKET_SIZE && trySplit(cur)) {
                        Node child = (point[cur.splitDim] <= cur.splitVal) ? cur.left : cur.right;
                        child.expandBounds(point);
                        insert(child, point, value, slot);
                    } else {
                        int nc = cur.pts.length * 2;
                        cur.pts = Arrays.copyOf(cur.pts, nc);
                        cur.vals = Arrays.copyOf(cur.vals, nc);
                        cur.slots = Arrays.copyOf(cur.slots, nc);
                        insert(cur, point, value, slot);
                    }
                } else {
                    insert(cur, point, value, slot);
                }
                size++;
            }

            private void rebuild() {
                double[][] allPts = new double[size][];
                Object[] allVals = new Object[size];
                int[] allSlots = new int[size];
                int n = 0;
                for (int s = 0; s < maxSize; s++) {
                    Node lf = ringLeaf[s];
                    int idx = ringIdx[s];
                    if (lf != null && idx >= 0 && idx < lf.count && lf.slots[idx] == s && n < allPts.length) {
                        allPts[n] = lf.pts[idx];
                        allVals[n] = lf.vals[idx];
                        allSlots[n] = s;
                        n++;
                    }
                    ringLeaf[s] = null;
                    ringIdx[s] = -1;
                }
                root = new Node(dim, BUCKET_SIZE);
                nodeCount = 1;
                evictions = 0;
                size = 0;
                for (int i = 0; i < n; i++) {
                    insertNew(allPts[i], allVals[i], allSlots[i]);
                }
            }

            private void insert(Node leaf, double[] p, Object v, int slot) {
                int idx = leaf.count++;
                leaf.pts[idx] = p;
                leaf.vals[idx] = v;
                leaf.slots[idx] = slot;
                if (slot >= 0) { ringLeaf[slot] = leaf; ringIdx[slot] = idx; }
            }

            private boolean trySplit(Node leaf) {
                int bestDim = -1;
                double bestSpread = 1e-12;
                for (int d = 0; d < dim; d++) {
                    double lo = Double.POSITIVE_INFINITY, hi = Double.NEGATIVE_INFINITY;
                    for (int i = 0; i < leaf.count; i++) {
                        double v = leaf.pts[i][d];
                        if (v < lo) lo = v;
                        if (v > hi) hi = v;
                    }
                    if (hi - lo > bestSpread) { bestSpread = hi - lo; bestDim = d; }
                }
                if (bestDim < 0) return false;
                double lo = Double.POSITIVE_INFINITY, hi = Double.NEGATIVE_INFINITY;
                for (int i = 0; i < leaf.count; i++) {
                    double v = leaf.pts[i][bestDim];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                double mid = 0.5 * (lo + hi);
                int lc = 0;
                for (int i = 0; i < leaf.count; i++) if (leaf.pts[i][bestDim] <= mid) lc++;
                if (lc == 0 || lc == leaf.count) return false;
                Node l = new Node(dim, Math.max(BUCKET_SIZE, lc + 4));
                Node r = new Node(dim, Math.max(BUCKET_SIZE, (leaf.count - lc) + 4));
                for (int i = 0; i < leaf.count; i++) {
                    Node dst = (leaf.pts[i][bestDim] <= mid) ? l : r;
                    dst.expandBounds(leaf.pts[i]);
                    int idx = dst.count++;
                    dst.pts[idx] = leaf.pts[i];
                    dst.vals[idx] = leaf.vals[i];
                    dst.slots[idx] = leaf.slots[i];
                    if (leaf.slots[i] >= 0) { ringLeaf[leaf.slots[i]] = dst; ringIdx[leaf.slots[i]] = idx; }
                }
                leaf.isLeaf = false;
                leaf.splitDim = bestDim;
                leaf.splitVal = mid;
                leaf.left = l;
                leaf.right = r;
                leaf.pts = null; leaf.vals = null; leaf.slots = null; leaf.count = 0;
                nodeCount += 2;
                return true;
            }

            List<KdEntry<T>> nearestNeighbor(double[] target, int k) {
                if (size == 0 || k <= 0) return Collections.emptyList();
                int cap = Math.min(k, size);
                KdTreeManhattan.MaxHeap heap = new KdTreeManhattan.MaxHeap(cap);
                search(root, target, heap);
                List<KdEntry<T>> out = new ArrayList<>(heap.size);
                for (int i = 0; i < heap.size; i++) {
                    out.add(new KdEntry<>(heap.dist[i], castVal(heap.val[i])));
                }
                return out;
            }

            @SuppressWarnings("unchecked")
            private T castVal(Object o) { return (T) o; }

            private void search(Node node, double[] target, KdTreeManhattan.MaxHeap heap) {
                if (node.isLeaf) {
                    for (int i = 0; i < node.count; i++) {
                        double[] p = node.pts[i];
                        double d2 = 0.0, lim = heap.maxDist;
                        for (int j = 0; j < dim; j++) {
                            double df = target[j] - p[j];
                            d2 += df * df;
                            if (d2 >= lim) break;
                        }
                        if (d2 < lim) heap.offer(d2, node.vals[i]);
                    }
                    return;
                }
                Node near = (target[node.splitDim] <= node.splitVal) ? node.left : node.right;
                Node far = (near == node.left) ? node.right : node.left;
                if (near != null) search(near, target, heap);
                if (far != null) {
                    double bd = 0.0, lim = heap.maxDist;
                    for (int i = 0; i < dim; i++) {
                        double t = target[i];
                        if (t < far.minB[i]) { double df = far.minB[i] - t; bd += df * df; }
                        else if (t > far.maxB[i]) { double df = t - far.maxB[i]; bd += df * df; }
                        if (bd >= lim) break;
                    }
                    if (bd < lim) search(far, target, heap);
                }
            }
        }

        // ---------------------------------------------------------------------
        // DUEL MATH, GEOMETRY, FIELD, PHYSICS & BINS
        // ---------------------------------------------------------------------
        static double clip(double v, double lo, double hi) {
            return Math.max(lo, Math.min(hi, v));
        }

        static double sqr(double v) {
            return v * v;
        }

        static int nonzeroSign(double v) {
            return v < 0 ? -1 : 1;
        }

        static boolean inBounds(double x, double lo, double hi) {
            return x >= lo && x <= hi;
        }

        static boolean inBounds(double x, double[] b) {
            return x >= b[0] && x <= b[1];
        }

        static void normalizeArray(double[] arr) {
            double s = 0.0;
            for (double v : arr) s += v;
            if (s > 1e-12) {
                double inv = 1.0 / s;
                for (int i = 0; i < arr.length; i++) arr[i] *= inv;
            }
        }

        static void softmaxArray(double[] arr, double maxLogit) {
            double sum = 0.0;
            for (int i = 0; i < arr.length; i++) {
                double e = Math.exp(arr[i] - maxLogit);
                arr[i] = e;
                sum += e;
            }
            if (sum > 1e-12) {
                double inv = 1.0 / sum;
                for (int i = 0; i < arr.length; i++) arr[i] *= inv;
            }
        }

        static final class DuelRange {
            double start = Double.POSITIVE_INFINITY;
            double end = Double.NEGATIVE_INFINITY;

            DuelRange() {}
            DuelRange(double s, double e) { this.start = s; this.end = e; }
            DuelRange(DuelRange o) { this.start = o.start; this.end = o.end; }

            static DuelRange fromUnsorted(double a, double b) {
                return a <= b ? new DuelRange(a, b) : new DuelRange(b, a);
            }

            void update(double v) {
                if (v < start) start = v;
                if (v > end) end = v;
            }

            void merge(DuelRange o) {
                if (o.start < start) start = o.start;
                if (o.end > end) end = o.end;
            }

            boolean isEmpty() {
                return start > end;
            }

            double middle() {
                return 0.5 * (start + end);
            }
        }

        static final class DuelGFBins {
            final int nBins;
            final double binWidth;
            final double[] lowerGF;
            final double[] upperGF;
            final double[] midPoint;

            DuelGFBins(int nBins) {
                this.nBins = nBins;
                this.binWidth = 2.0 / nBins;
                this.lowerGF = new double[nBins];
                this.upperGF = new double[nBins];
                this.midPoint = new double[nBins];
                for (int i = 0; i < nBins; i++) {
                    lowerGF[i] = i * binWidth - 1.0;
                    upperGF[i] = (i + 1) * binWidth - 1.0;
                    midPoint[i] = (i + 0.5) * binWidth - 1.0;
                }
            }

            int getBin(double gf) {
                int b = (int) Math.round(((gf + 1.0) / binWidth) - 0.5);
                return Math.max(0, Math.min(nBins - 1, b));
            }

            double binWeight(DuelRange r, int bin) {
                double lo = Math.max(lowerGF[bin], r.start);
                double hi = Math.min(upperGF[bin], r.end);
                return Math.max(0.0, hi - lo) / binWidth;
            }

            int expKernelWidth(double lambda) {
                return (int) Math.round(-Math.log(0.02) / (lambda * binWidth));
            }

            void updateBinsWithExpKernel(double[] bins, double gf, double lambda, double weight) {
                int bin = getBin(gf);
                int maxDiff = expKernelWidth(lambda);
                int lo = Math.max(0, bin - maxDiff);
                int hi = Math.min(nBins - 1, bin + maxDiff);
                for (int i = lo; i <= hi; i++) {
                    bins[i] += weight * Math.exp(Math.abs(midPoint[i] - gf) * -lambda);
                }
            }
        }

        static final class DuelPhysics {
            static double nextVelocity(double v, int d) {
                if (d == 0) {
                    return v - Math.signum(v) * Math.min(decel(Math.abs(v)), Math.abs(v));
                }
                return clip(v + d * (Math.signum(v) * d < 0 ? decel(Math.abs(v)) : 1.0), -8.0, 8.0);
            }

            static double decel(double speed) {
                return clip(1.0 + speed * 0.5, 1.0, 2.0);
            }

            static double maxTurn(double v) {
                return Math.PI / 18.0 - Math.abs(v) * Math.PI / 240.0;
            }

            static double turnIncrement(double t, double v) {
                double m = maxTurn(v);
                return clip(t, -m, m);
            }

            static double bulletSpeed(double power) {
                return 20.0 - 3.0 * clip(power, 0.1, 3.0);
            }

            static double bulletDamage(double power) {
                return 4.0 * power + Math.max(2.0 * (power - 1.0), 0.0);
            }

            static double bulletDamage(double power, double enemyEnergy) {
                return Math.min(enemyEnergy, bulletDamage(power));
            }

            static double gunHeat(double power) {
                return 1.0 + power / 5.0;
            }
        }

        static final class DuelField {
            private static final double FANCY_SMOOTH_MARGIN = 18.1;
            private static final double TURNING_RADIUS = 91.0 * 8.0 / (2.0 * Math.PI);

            double width, height;
            double N, S, E, W;
            Rectangle2D.Double rect;
            Point2D.Double center;
            double gunCoolingRate = 0.1;

            void onBattleStart(AdvancedRobot bot) {
                width = bot.getBattleFieldWidth();
                height = bot.getBattleFieldHeight();
                rect = new Rectangle2D.Double(18.0, 18.0, width - 36.0, height - 36.0);
                center = new Point2D.Double(width * 0.5, height * 0.5);
                gunCoolingRate = bot.getGunCoolingRate();
                N = height - FANCY_SMOOTH_MARGIN;
                S = FANCY_SMOOTH_MARGIN;
                E = width - FANCY_SMOOTH_MARGIN;
                W = FANCY_SMOOTH_MARGIN;
            }

            Point2D.Double mirrorLocation(Point2D.Double loc) {
                return new Point2D.Double(2.0 * center.x - loc.x, 2.0 * center.y - loc.y);
            }

            DuelPredictState wallCollisionCheck(DuelPredictState state) {
                if (!rect.contains(state.location)) {
                    return new DuelPredictState(
                            new Point2D.Double(clip(state.location.x, 18.0, width - 18.0),
                                    clip(state.location.y, 18.0, height - 18.0)),
                            state.heading, 0.0, state.gameTime);
                }
                return state;
            }

            double wallDistance(Point2D.Double loc) {
                return Math.min(Math.min(loc.x, loc.y), Math.min(width - loc.x, height - loc.y));
            }

            double orbitalWallDistance(DuelBotState myS, DuelBotState enS, int orbitDir, double maxEsc) {
                double ab = myS.absoluteBearing(enS);
                double dist = myS.distance(enS);
                double wd = 0.0;
                double hi = 0.0, lo = (1.5 * maxEsc) + 0.01;
                for (int i = 0; i < 12; i++) {
                    wd = 0.5 * (lo + hi);
                    Point2D.Double p = DuelGeom.project(myS.location, ab + orbitDir * wd, dist);
                    if (rect.contains(p)) lo = wd;
                    else hi = wd;
                }
                return Math.min(wd / Math.max(1e-6, maxEsc), 1.5);
            }

            double walkingStickSmooth(Point2D.Double loc, double heading, int dir, int orbitDir, double stickLen, double margin) {
                boolean top = false, right = false, bottom = false, left = false;
                int smoothedWall = 0;
                Point2D.Double proj = DuelGeom.project(loc, heading, stickLen * dir);
                if (proj.x < margin) left = true;
                else if (proj.x > width - margin) right = true;
                if (proj.y < margin) bottom = true;
                else if (proj.y > height - margin) top = true;

                if (top) {
                    if (right) smoothedWall = (orbitDir == 1) ? 2 : 1;
                    else if (left) smoothedWall = (orbitDir == 1) ? 1 : 4;
                    else smoothedWall = 1;
                } else if (bottom) {
                    if (right) smoothedWall = (orbitDir == 1) ? 3 : 2;
                    else if (left) smoothedWall = (orbitDir == 1) ? 4 : 3;
                    else smoothedWall = 3;
                } else {
                    if (right) smoothedWall = 2;
                    else if (left) smoothedWall = 4;
                }

                if (smoothedWall == 1) {
                    heading = orbitDir * Math.acos(clip((height - margin - loc.y) / stickLen, -1.0, 1.0));
                } else if (smoothedWall == 2) {
                    heading = (Math.PI * 0.5) + orbitDir * Math.acos(clip((width - margin - loc.x) / stickLen, -1.0, 1.0));
                } else if (smoothedWall == 3) {
                    heading = Math.PI + orbitDir * Math.acos(clip((loc.y - margin) / stickLen, -1.0, 1.0));
                } else if (smoothedWall == 4) {
                    heading = (1.5 * Math.PI) + orbitDir * Math.acos(clip((loc.x - margin) / stickLen, -1.0, 1.0));
                }
                if (dir == -1 && smoothedWall != 0) {
                    heading += Math.PI;
                }
                return heading;
            }

            double fancyStickSmooth(double heading, double speed, double x, double y, int orbitDir) {
                if (heading > Math.PI) {
                    if (shouldSmooth(heading - Math.PI, speed, x - W, orbitDir)) {
                        heading = smoothAngle(speed, x - W, orbitDir) + Math.PI;
                    }
                } else if (heading < Math.PI) {
                    if (shouldSmooth(heading, speed, E - x, orbitDir)) {
                        heading = smoothAngle(speed, E - x, orbitDir);
                    }
                }
                if (heading < Math.PI * 0.5 || heading > 1.5 * Math.PI) {
                    if (shouldSmooth(heading + Math.PI * 0.5, speed, N - y, orbitDir)) {
                        heading = smoothAngle(speed, N - y, orbitDir) - Math.PI * 0.5;
                    }
                } else if (heading > Math.PI * 0.5 && heading < 1.5 * Math.PI) {
                    if (shouldSmooth(heading - Math.PI * 0.5, speed, y - S, orbitDir)) {
                        heading = smoothAngle(speed, y - S, orbitDir) + Math.PI * 0.5;
                    }
                }
                return heading;
            }

            private double smoothAngle(double speed, double wd, int orbitDir) {
                if (wd < 0.01) return orbitDir == 1 ? Math.PI : 0.0;
                double ratio = clip((wd - TURNING_RADIUS) / Math.sqrt(sqr(TURNING_RADIUS) + sqr(speed)), -1.0, 1.0);
                double h = Math.acos(ratio) + Math.atan(speed / TURNING_RADIUS);
                return (orbitDir == 1) ? h : (Math.PI - h);
            }

            private boolean shouldSmooth(double heading, double speed, double wd, int orbitDir) {
                wd -= speed * Math.sin(heading);
                if (wd < 0.0) return true;
                wd -= (1.0 + Math.sin(heading + orbitDir * Math.PI * 0.5)) * TURNING_RADIUS;
                return wd < 0.0;
            }
        }

        static final class DuelGeom {
            static final double MAX_BOT_HALF_WIDTH = Math.sqrt(2.0) * 18.001;
            static final double MAX_BOT_WIDTH = 2.0 * MAX_BOT_HALF_WIDTH;

            static double maxBotAngle(double dist) {
                return Math.atan(MAX_BOT_WIDTH / Math.max(1.0, dist));
            }

            static double maxHalfBotAngle(double dist) {
                return Math.atan(MAX_BOT_HALF_WIDTH / Math.max(1.0, dist));
            }

            static Point2D.Double project(Point2D.Double src, double heading, double dist) {
                return new Point2D.Double(src.x + Math.sin(heading) * dist, src.y + Math.cos(heading) * dist);
            }

            static double absBearing(Point2D.Double src, Point2D.Double dst) {
                return Math.atan2(dst.x - src.x, dst.y - src.y);
            }

            static double offset(Point2D.Double src, Point2D.Double dst, double bearing) {
                return Utils.normalRelativeAngle(absBearing(src, dst) - bearing);
            }

            static int orbitDir(double ab, double heading, int moveDir) {
                return nonzeroSign(Math.sin(heading - ab) * moveDir);
            }

            static double simpleMEA(double speed) {
                return Math.asin(Math.min(1.0, 8.0 / Math.max(8.0, speed)));
            }

            static double minDistToBot(Point2D.Double src, Point2D.Double loc) {
                double dx = Math.max(0.0, Math.abs(src.x - loc.x) - 18.0);
                double dy = Math.max(0.0, Math.abs(src.y - loc.y) - 18.0);
                return Math.hypot(dx, dy);
            }

            static double maxDistToBot(Point2D.Double src, Point2D.Double loc) {
                double dx = Math.abs(src.x - loc.x) + 18.0;
                double dy = Math.abs(src.y - loc.y) + 18.0;
                return Math.hypot(dx, dy);
            }

            static double[] getXIntercepts(Point2D.Double c, double rSq, double y) {
                double root = rSq - sqr(y - c.y);
                if (root < 0.0) return new double[0];
                root = Math.sqrt(root);
                return new double[]{c.x + root, c.x - root};
            }

            static double[] getYIntercepts(Point2D.Double c, double rSq, double x) {
                double root = rSq - sqr(x - c.x);
                if (root < 0.0) return new double[0];
                root = Math.sqrt(root);
                return new double[]{c.y + root, c.y - root};
            }

            static Point2D.Double circleLineSegIntercept(Point2D.Double s0, Point2D.Double s1, Point2D.Double c, double r) {
                double dx = s1.x - s0.x, dy = s1.y - s0.y;
                double fx = s0.x - c.x, fy = s0.y - c.y;
                double a = dx * dx + dy * dy;
                if (a < 1e-12) return null;
                double b = 2.0 * (dx * fx + dy * fy);
                double cc = fx * fx + fy * fy - r * r;
                double disc = b * b - 4.0 * a * cc;
                if (disc < 0.0) return null;
                disc = Math.sqrt(disc);
                double t1 = (-b - disc) / (2.0 * a);
                if (t1 >= 0.0 && t1 <= 1.0) return new Point2D.Double(s0.x + dx * t1, s0.y + dy * t1);
                double t2 = (-b + disc) / (2.0 * a);
                if (t2 >= 0.0 && t2 <= 1.0) return new Point2D.Double(s0.x + dx * t2, s0.y + dy * t2);
                return null;
            }

            // Non-iterative Apollonius In-Field Precise Maximum Escape Angles
            static double[] inFieldMEA(DuelField field, Point2D.Double src, Point2D.Double tgt, double speed) {
                double ab = absBearing(src, tgt);
                double dist = src.distance(tgt);
                double r1 = 8.0 * dist / (speed + 8.0);
                double r2 = 8.0 * dist / Math.max(0.5, speed - 8.0);
                double radius = 0.5 * (r1 + r2);
                Point2D.Double center = project(tgt, ab, radius - r1);

                DuelRange range = new DuelRange();
                double cd = src.distance(center);
                if (radius < cd) {
                    double cab = absBearing(src, center);
                    double tangAng = Math.asin(clip(radius / cd, -1.0, 1.0));
                    double tangLen = Math.sqrt(Math.max(0.0, cd * cd - radius * radius));
                    Point2D.Double tp1 = project(src, cab - tangAng, tangLen);
                    Point2D.Double tp2 = project(src, cab + tangAng, tangLen);
                    if (field.rect.contains(tp1)) range.update(offset(src, tp1, ab));
                    if (field.rect.contains(tp2)) range.update(offset(src, tp2, ab));
                }
                double rSq = radius * radius;
                double xMin = field.rect.x, xMax = xMin + field.rect.width;
                double yMin = field.rect.y, yMax = yMin + field.rect.height;
                for (double y : new double[]{yMin, yMax}) {
                    for (double x : getXIntercepts(center, rSq, y)) {
                        if (inBounds(x, xMin, xMax)) range.update(offset(src, new Point2D.Double(x, y), ab));
                    }
                }
                for (double x : new double[]{xMin, xMax}) {
                    for (double y : getYIntercepts(center, rSq, x)) {
                        if (inBounds(y, yMin, yMax)) range.update(offset(src, new Point2D.Double(x, y), ab));
                    }
                }
                if (range.isEmpty()) {
                    double simple = simpleMEA(speed);
                    return new double[]{simple, simple};
                }
                return new double[]{Math.max(Math.abs(range.start), 0.001), Math.max(range.end, 0.001)};
            }

            static double wallRestriction(DuelField field, Point2D.Double src, Point2D.Double tgt, double speed) {
                double[] mae = inFieldMEA(field, src, tgt, speed);
                return (mae[0] + mae[1]) / (2.0 * simpleMEA(speed));
            }
        }

        static final class DuelMovingAvg {
            private final double decay;
            private double num = 0.0;
            private double den = 0.0;

            DuelMovingAvg(double decay) {
                this.decay = decay;
            }

            void update(double v) {
                num = num * decay + v;
                den = den * decay + 1.0;
            }

            double get() {
                return den <= 1e-12 ? 0.0 : num / den;
            }
        }

        static final class DuelHitRate {
            static final int PRIOR_HITS = 1;
            static final int PRIOR_SHOTS = 12;

            private int hits = 0;
            private int shots = 0;
            private int shotsPassed = 0;
            private double damage = 0.0;
            private double damageThisRound = 0.0;
            private double totalWeight = 0.0;
            private double approxScore = 0.0;

            void initRound() {
                damageThisRound = 0.0;
            }

            double estimateHitRate(double power) {
                double hr = ((double) hits + PRIOR_HITS) / (shotsPassed + PRIOR_SHOTS);
                double scale = (shotsPassed == 0) ? 1.0
                        : (totalWeight / shotsPassed) / DuelGeom.simpleMEA(DuelPhysics.bulletSpeed(power));
                return clip(hr * scale, 0.001, 0.999);
            }

            double getHitRate() {
                return hits / Math.max(1.0, (double) shotsPassed);
            }

            double getMinHitRate() {
                return Math.max(getHitRate() - ciWidth(), 0.0);
            }

            double getMaxHitRate() {
                return Math.min(getHitRate() + ciWidth(), 1.0);
            }

            private double ciWidth() {
                double z = (shotsPassed < 50) ? 1.282 : 0.842;
                double p = getHitRate();
                return z * Math.sqrt(p * (1.0 - p) / Math.max(1.0, shotsPassed));
            }

            boolean hitRateInBounds(double min, double max) {
                return min <= getMaxHitRate() && max >= getMinHitRate();
            }

            double getDamageThisRound() { return damageThisRound; }
            double getDamage() { return damage; }
            int getHits() { return hits; }
            int getShots() { return shots; }
            double getApproxScore() { return approxScore; }

            void clear() {
                hits = 0;
                shots = 0;
                shotsPassed = 0;
                damage = 0.0;
                damageThisRound = 0.0;
                totalWeight = 0.0;
            }

            void logShot() { shots++; }

            void logShotPassed(double power) {
                shotsPassed++;
                totalWeight += DuelGeom.simpleMEA(DuelPhysics.bulletSpeed(power));
            }

            void logHit(double dmg) {
                hits++;
                damage += dmg;
                damageThisRound += dmg;
            }

            void onRoundEnd(boolean won) {
                approxScore += damageThisRound * (won ? 1.2 : 1.0) + (won ? 60.0 : 0.0);
            }
        }

        static class DuelPredictState {
            final Point2D.Double location;
            final double heading;
            final double velocity;
            final long gameTime;

            DuelPredictState(Point2D.Double loc, double heading, double vel, long time) {
                this.location = loc;
                this.heading = heading;
                this.velocity = vel;
                this.gameTime = time;
            }

            DuelPredictState getNextState(double turn) {
                return getNextStateVel(velocity, turn);
            }

            DuelPredictState getNextState(int dir, double turn) {
                return getNextStateVel(DuelPhysics.nextVelocity(velocity, dir), turn);
            }

            private DuelPredictState getNextStateVel(double nextVel, double turn) {
                double nextH = heading + DuelPhysics.turnIncrement(turn, velocity);
                return new DuelPredictState(DuelGeom.project(location, nextH, nextVel), nextH, nextVel, gameTime + 1);
            }

            DuelPredictState predictNextState(DuelPredictState prev) {
                double turn = Utils.normalRelativeAngle(heading - prev.heading);
                if (Math.abs(velocity - prev.velocity) < 1e-4) {
                    return getNextState(turn);
                }
                return getNextState((int) Math.signum(velocity - prev.velocity), turn);
            }

            double distance(DuelPredictState o) {
                return location.distance(o.location);
            }

            double absoluteBearing(DuelPredictState o) {
                return DuelGeom.absBearing(location, o.location);
            }

            double offset(DuelPredictState o, double bearing) {
                return DuelGeom.offset(location, o.location, bearing);
            }

            boolean collidesWith(DuelPredictState o) {
                if (location.x - 18.01 < o.location.x + 18.01
                        && location.x + 18.01 > o.location.x - 18.01
                        && location.y - 18.01 < o.location.y + 18.01
                        && location.y + 18.01 > o.location.y - 18.01) {
                    double b = Utils.normalRelativeAngle(absoluteBearing(o) - heading);
                    return (velocity > 0 && b > -Math.PI * 0.5 && b < Math.PI * 0.5)
                            || (velocity < 0 && (b < -Math.PI * 0.5 || b > Math.PI * 0.5));
                }
                return false;
            }
        }

        static final class DuelBotState extends DuelPredictState {
            long lastFireTime;
            int shotsFired;
            double gunHeat;
            double energy;

            DuelBotState(Point2D.Double loc, double heading, double vel, double energy,
                         double gunHeat, int shotsFired, long lastFireTime, long time) {
                super(loc, heading, vel, time);
                this.energy = energy;
                this.gunHeat = gunHeat;
                this.shotsFired = shotsFired;
                this.lastFireTime = lastFireTime;
            }

            DuelBotState(DuelPredictState ps, DuelBotState cur) {
                super(ps.location, ps.heading, ps.velocity, ps.gameTime);
                this.shotsFired = cur.shotsFired;
                this.energy = cur.energy;
                this.gunHeat = cur.gunHeat;
                this.lastFireTime = cur.lastFireTime;
            }

            DuelBotState nextBotState(int dir, double turn, double coolRate) {
                DuelPredictState p = super.getNextState(dir, turn);
                return new DuelBotState(p.location, p.heading, p.velocity, energy, gunHeat - coolRate, shotsFired, lastFireTime, gameTime + 1);
            }

            DuelBotState predictNextBotState(DuelPredictState prev, double coolRate) {
                DuelPredictState p = super.predictNextState(prev);
                return new DuelBotState(p.location, p.heading, p.velocity, energy, gunHeat - coolRate, shotsFired, lastFireTime, gameTime + 1);
            }

            DuelPredictState asPredictState() {
                return new DuelPredictState(location, heading, velocity, gameTime);
            }

            void updateFromFire(double power) {
                gunHeat = DuelPhysics.gunHeat(power);
                energy -= power;
                lastFireTime = gameTime;
                shotsFired++;
            }

            void updateFromBulletHit(double power) {
                energy += power * 3.0;
            }

            void updateFromHitByBullet(double power) {
                energy = Math.max(energy - DuelPhysics.bulletDamage(power), 0.0);
            }
        }

        static final class DuelBullet {
            final Point2D.Double source;
            final double heading;
            final double speed;
            final long fireTime;

            DuelBullet(Point2D.Double src, double heading, double speed, long fireTime) {
                this.source = src;
                this.heading = heading;
                this.speed = speed;
                this.fireTime = fireTime;
            }

            DuelBullet(DuelWave w, double heading) {
                this(w.source, heading, w.speed, w.fireTime);
            }

            Point2D.Double getLocation(long t) {
                return DuelGeom.project(source, heading, speed * (t - fireTime));
            }

            Point2D.Double getMidpoint(long t) {
                return DuelGeom.project(source, heading, speed * (t - fireTime + 0.5));
            }
        }

        static final class DuelGameState {
            static final int HISTORY_CAP = 100;
            static final int FUTURE_CAP = 10;

            final DuelField field;
            final DuelHitRate myHitRate = new DuelHitRate();
            final DuelHitRate enemyHitRate = new DuelHitRate();

            DuelBotState myState;
            DuelBotState enemyState;
            List<DuelBotState> myHistory;
            List<DuelBotState> enemyHistory;
            int roundSkippedTurns = 0;
            int totalSkippedTurns = 0;
            int cpuGuardLevel = 0;
            List<DuelBotState> myFuture;
            List<DuelBotState> enemyFuture;

            double lastEnemyBulletPower = 0.1;
            double enemyFirstShotBulletPower = 0.1;
            double initialEnemyGunHeat = 3.0;
            long midRoundInitTime = -1L;
            boolean skipFirstFireDetect = false;
            boolean wallMaskingDetected = false;
            int wallMaskingCount = 0;
            long lastAmbiguousWallHitTime = -1000;
            boolean enemyFiredThisRound;
            boolean enemyFiredLastTick;
            boolean enemyIsAlive;
            int roundNum;
            long gameTime;
            long lastCollideTime = -1;
            long lastEnemyCollideTime = -1;

            DuelGameState(DuelField field) {
                this.field = field;
            }

            void onRoundStart(AdvancedRobot bot) {
                myState = null;
                enemyState = null;
                myHistory = new ArrayList<>();
                enemyHistory = new ArrayList<>();
                roundSkippedTurns = 0;
                cpuGuardLevel = (totalSkippedTurns >= 8) ? 1 : 0;
                myFuture = new ArrayList<>();
                enemyFuture = new ArrayList<>();
                lastCollideTime = -1;
                lastEnemyCollideTime = -1;
                lastAmbiguousWallHitTime = -1000;
                initialEnemyGunHeat = bot.getGunHeat();
                midRoundInitTime = -1L;
                skipFirstFireDetect = false;
                lastEnemyBulletPower = enemyFirstShotBulletPower;
                enemyFiredLastTick = false;
                enemyFiredThisRound = false;
                gameTime = 0;
                myHitRate.initRound();
                enemyHitRate.initRound();
                roundNum = bot.getRoundNum();
                enemyIsAlive = true;
            }

            void updateWithoutScan(AdvancedRobot bot) {
                updateMyStates(bot);
                if (enemyState == null) return;
                while (enemyState.gameTime < gameTime) {
                    enemyState = enemyState.nextBotState(0, 0.0, field.gunCoolingRate);
                    if (bot.getOthers() == 0) {
                        enemyIsAlive = false;
                        enemyState.energy = 0.0;
                    }
                    pushState(enemyState, enemyHistory);
                }
                setFutureStates();
            }

            void update(AdvancedRobot bot, ScannedRobotEvent e) {
                updateMyStates(bot);
                DuelBotState prevEn = enemyState;
                double initEnHeat = (midRoundInitTime >= 0L)
                        ? Math.max(0.0, initialEnemyGunHeat - field.gunCoolingRate * Math.max(0L, bot.getTime() - midRoundInitTime))
                        : bot.getGunHeat();
                enemyState = new DuelBotState(
                        DuelGeom.project(myState.location, bot.getHeadingRadians() + e.getBearingRadians(), e.getDistance()),
                        e.getHeadingRadians(),
                        e.getVelocity(),
                        e.getEnergy(),
                        prevEn == null ? initEnHeat : prevEn.gunHeat - field.gunCoolingRate,
                        enemyHitRate.getShots(),
                        prevEn == null ? 0 : prevEn.lastFireTime,
                        bot.getTime());
                pushState(enemyState, enemyHistory);
                if (myHistory.size() == 1 || prevEn == null) {
                    setFutureStates();
                    return;
                }

                double rawZap = (myHistory.size() < 2) ? 0.0 : (myHistory.get(1).energy - myState.energy);
                double zapDamage = (Math.abs(rawZap - 0.1) < 1e-4) ? 0.1 : 0.0;
                double rawDrop = prevEn.energy - enemyState.energy - zapDamage;
                double wallDamage = 0.0;
                if (Math.abs(enemyState.velocity) == 0.0
                        && Math.abs(prevEn.velocity) > 1.0
                        && field.wallDistance(enemyState.location) < 20.0) {
                    double prevV = Math.abs(prevEn.velocity);
                    double moveDist = prevEn.location.distance(enemyState.location);
                    double vMin = Math.max(moveDist, Math.max(0.0, prevV - 2.0));
                    double vMax = Math.min(8.0, prevV + 1.0);
                    double minWallDmg = Math.max(0.0, vMin * 0.5 - 1.0);
                    double maxWallDmg = Math.max(0.0, vMax * 0.5 - 1.0);
                    double predV = enemyFuture.isEmpty() ? prevV : Math.abs(enemyFuture.get(0).velocity);
                    double predWallDmg = Math.max(0.0, predV * 0.5 - 1.0);
                    if (prevEn.gunHeat < 1e-4 && rawDrop - predWallDmg > 3.0001 && rawDrop - maxWallDmg <= 3.0001) {
                        // Mathematically impossible without firing: enemy accelerated into wall (>2.0) to push total drop >3.0!
                        wallMaskingDetected = true;
                        wallMaskingCount++;
                        wallDamage = Math.min(maxWallDmg, Math.max(predWallDmg, rawDrop - 3.0));
                    } else if (prevEn.gunHeat < 1e-4 && rawDrop > maxWallDmg + 1e-4 && rawDrop - predWallDmg <= 0.09999) {
                        // Mathematically impossible without firing: enemy decelerated into wall to mask shot!
                        wallMaskingDetected = true;
                        wallMaskingCount++;
                        wallDamage = minWallDmg;
                    } else if (wallMaskingDetected && prevEn.gunHeat < 1e-4
                            && rawDrop - minWallDmg > 0.09999 && rawDrop - maxWallDmg <= 3.0001) {
                        wallMaskingCount++;
                        wallDamage = (rawDrop - minWallDmg > 3.0001)
                                ? Math.min(maxWallDmg, rawDrop - 3.0) : minWallDmg;
                    } else {
                        wallDamage = predWallDmg;
                        if (prevEn.gunHeat < 1e-4
                                && rawDrop - minWallDmg > 0.09999 && rawDrop - predWallDmg <= 0.09999) {
                            lastAmbiguousWallHitTime = gameTime;
                        }
                    }
                }
                double eDrop = rawDrop - wallDamage;
                if (skipFirstFireDetect) {
                    skipFirstFireDetect = false;
                    enemyFiredLastTick = false;
                } else {
                    enemyFiredLastTick = (enemyState.energy == 0.0 || eDrop > 0.09999)
                            && eDrop > 0.001 && eDrop < 3.0001 && prevEn.gunHeat < 1e-4;
                }
                if (enemyFiredLastTick) {
                    double bp = clip(eDrop, 0.1, 3.0);
                    if (!enemyFiredThisRound) {
                        enemyFirstShotBulletPower = bp;
                        enemyFiredThisRound = true;
                    }
                    lastEnemyBulletPower = bp;
                    prevEn.updateFromFire(bp);
                    enemyState.gunHeat = prevEn.gunHeat - field.gunCoolingRate;
                    enemyState.lastFireTime = prevEn.lastFireTime;
                    enemyState.shotsFired = prevEn.shotsFired;
                    enemyHitRate.logShot();
                }
                if (enemyState.gunHeat < -10.0 * field.gunCoolingRate && myState.energy - enemyState.energy < 10.0) {
                    lastEnemyBulletPower = 0.1;
                }
                setFutureStates();
            }

            void setMyFutureStates(List<DuelBotState> states) {
                myFuture = states;
            }

            DuelBotState getMyState(int tick) {
                return getState(true, tick);
            }

            DuelBotState getEnemyState(int tick) {
                return getState(false, tick);
            }

            void onFire(double power) {
                if (myState != null) myState.updateFromFire(power);
                myHitRate.logShot();
            }

            void onBulletHit(BulletHitEvent e) {
                if (myState != null && enemyState != null) {
                    double p = e.getBullet().getPower();
                    enemyState.updateFromHitByBullet(p);
                    myState.updateFromBulletHit(p);
                    myHitRate.logHit(DuelPhysics.bulletDamage(p, enemyState.energy + DuelPhysics.bulletDamage(p)));
                    myHitRate.logShotPassed(p);
                }
            }

            void onHitByBullet(HitByBulletEvent e) {
                if (myState != null && enemyState != null) {
                    double p = e.getPower();
                    double prevMyE = myState.energy;
                    myState.updateFromHitByBullet(p);
                    enemyState.updateFromBulletHit(p);
                    enemyHitRate.logHit(DuelPhysics.bulletDamage(p, prevMyE));
                    enemyHitRate.logShotPassed(p);
                }
            }

            void onHitRobot(HitRobotEvent e, AdvancedRobot bot) {
                if (myState != null && enemyState != null) {
                    myState.energy = Math.max(0.0, myState.energy - 0.6);
                    enemyState.energy = Math.max(0.0, enemyState.energy - 0.6);
                    if (e.isMyFault()) lastCollideTime = bot.getTime();
                    else lastEnemyCollideTime = bot.getTime();
                }
            }

            void onRoundEnd(boolean won) {
                myHitRate.onRoundEnd(won);
                enemyHitRate.onRoundEnd(!won);
            }

            private DuelBotState getState(boolean mine, int tick) {
                List<DuelBotState> list;
                if (tick <= 0) {
                    list = mine ? myHistory : enemyHistory;
                    tick = -tick;
                } else {
                    list = mine ? myFuture : enemyFuture;
                    tick -= 1;
                }
                if (list == null || list.isEmpty()) return mine ? myState : enemyState;
                return list.get(Math.min(list.size() - 1, tick));
            }

            private void pushState(DuelBotState s, List<DuelBotState> hist) {
                hist.add(0, s);
                if (hist.size() > HISTORY_CAP) hist.remove(hist.size() - 1);
            }

            private void updateMyStates(AdvancedRobot bot) {
                gameTime = bot.getTime();
                enemyFiredLastTick = false;
                if (myState == null || gameTime != myState.gameTime) {
                    myState = new DuelBotState(
                            new Point2D.Double(bot.getX(), bot.getY()),
                            bot.getHeadingRadians(),
                            bot.getVelocity(),
                            bot.getEnergy(),
                            myState == null ? bot.getGunHeat() : myState.gunHeat - field.gunCoolingRate,
                            myHitRate.getShots(),
                            myState == null ? 0 : myState.lastFireTime,
                            bot.getTime());
                    pushState(myState, myHistory);
                }
            }

            private void setFutureStates() {
                if (!myFuture.isEmpty()) {
                    DuelBotState pred = myFuture.remove(0);
                    if (Math.abs(myState.location.x - pred.location.x)
                            + Math.abs(myState.location.y - pred.location.y)
                            + Math.abs(Utils.normalRelativeAngle(myState.heading - pred.heading))
                            + Math.abs(myState.velocity - pred.velocity) > 1e-4) {
                        myFuture.clear();
                    }
                }
                enemyFuture.clear();
                if (!myHistory.isEmpty()) fillFuture(myHistory, myFuture);
                if (!enemyHistory.isEmpty()) fillFuture(enemyHistory, enemyFuture);
            }

            private void fillFuture(List<DuelBotState> hist, List<DuelBotState> fut) {
                while (fut.size() < FUTURE_CAP) {
                    int ci = fut.size() - 1;
                    int pi = fut.size() - 2;
                    DuelBotState cur = ci >= 0 ? fut.get(ci) : hist.get(Math.min(hist.size() - 1, -ci - 1));
                    DuelBotState prv = pi >= 0 ? fut.get(pi) : hist.get(Math.min(hist.size() - 1, -pi - 1));
                    fut.add(cur.predictNextBotState(prv, field.gunCoolingRate));
                }
            }
        }

        // ---------------------------------------------------------------------
        // WAVES, FOAM INTERSECTION, BULLET SHADOWS & 31-FEATURE EXTRACTOR
        // ---------------------------------------------------------------------
        static final class DuelFoam {
            final int status;
            final DuelRange hitOffsetRange;
            DuelFoam(int status, DuelRange r) { this.status = status; this.hitOffsetRange = r; }
        }

        static class DuelWave {
            static final int MIDAIR = 0, BREAKING = 1, WILL_PASS_THIS_TICK = 2, PASSED = 3;
            static final DuelGFBins BINS = new DuelGFBins(151);

            final Point2D.Double source;
            final long fireTime;
            final double power;
            final double speed;
            final double absoluteBearing;
            final int orbitDirection;
            final double[] maePrecise;

            int ticksUntilBreak;
            double radius;
            boolean hasBullet;
            boolean didHit;
            boolean didCollide;

            double hitOffset = 1000.0;
            final DuelRange visitOffsetRange = new DuelRange();
            boolean trackPreciseShadows;
            double[] shadows;
            DuelRange shadow;

            DuelWave(DuelField field, List<DuelBotState> myHist, List<DuelBotState> enHist,
                     double power, boolean hasBullet) {
                DuelBotState ms = myHist.get(0);
                this.source = ms.location;
                this.fireTime = ms.gameTime;
                this.power = power;
                this.speed = DuelPhysics.bulletSpeed(power);
                this.hasBullet = hasBullet;

                DuelBotState es = enHist.get(Math.min(1, enHist.size() - 1));
                int moveDir = 0;
                for (int i = 1; i < enHist.size(); i++) {
                    if (moveDir == 0) {
                        moveDir = (int) Math.signum(enHist.get(i).velocity);
                    } else {
                        break;
                    }
                }
                this.absoluteBearing = DuelGeom.absBearing(ms.location, es.location);
                this.orbitDirection = (moveDir == 0) ? 1 : DuelGeom.orbitDir(absoluteBearing, es.heading, moveDir);
                this.maePrecise = DuelGeom.inFieldMEA(field, ms.location, es.location, speed);
                this.shadows = new double[BINS.nBins];
            }

            int update(DuelBotState enState) {
                ticksUntilBreak = getTicksUntilBreak(enState);
                radius = (enState.gameTime - fireTime) * speed;
                DuelFoam f = getFoam(enState);
                if (f.status == BREAKING || f.status == WILL_PASS_THIS_TICK) {
                    visitOffsetRange.merge(f.hitOffsetRange);
                }
                if (f.status >= WILL_PASS_THIS_TICK && hitOffset > 100.0) {
                    hitOffset = visitOffsetRange.middle();
                }
                return f.status;
            }

            double getGF(Point2D.Double loc) {
                return getGF(DuelGeom.offset(source, loc, absoluteBearing));
            }

            double getGF(double offset) {
                offset = Utils.normalRelativeAngle(offset);
                offset /= (offset < 0.0) ? maePrecise[0] : maePrecise[1];
                offset *= orbitDirection;
                return clip(offset, -0.99999, 0.99999);
            }

            DuelRange getGFRange(DuelRange offRange) {
                return DuelRange.fromUnsorted(getGF(offRange.start), getGF(offRange.end));
            }

            double hitGF() {
                return getGF(hitOffset);
            }

            DuelRange hitGFRange() {
                return getGFRange(visitOffsetRange);
            }

            double getOffset(double gf) {
                gf *= orbitDirection;
                gf *= (gf < 0.0) ? maePrecise[0] : maePrecise[1];
                return gf;
            }

            double getBearing(double gf) {
                return absoluteBearing + getOffset(gf);
            }

            int getTicksUntilBreak(DuelPredictState st) {
                int closeT = (int) (DuelGeom.minDistToBot(source, st.location) / speed);
                return closeT - (int) (st.gameTime - fireTime);
            }

            int getTicksUntilPasses(DuelPredictState st) {
                return getTicksUntilPasses(st.location, st.gameTime);
            }

            int getTicksUntilPasses(Point2D.Double loc, long time) {
                int passT = 1 + (int) (DuelGeom.maxDistToBot(source, loc) / speed);
                return passT - (int) (time - fireTime);
            }

            boolean addBulletShadows(DuelBullet b) {
                return addBulletShadows(b, shadows);
            }

            boolean addBulletShadows(DuelBullet b, double[] s) {
                boolean changed = false;
                long startT = Math.max(b.fireTime, fireTime);
                for (long t = startT; t < startT + 140; t++) {
                    boolean bulletPassed = true;
                    double[] newShadows = null;
                    for (int bo = -1; bo <= 0; bo++) {
                        for (int wo = -1; wo <= 0; wo++) {
                            if (bo == -1 && wo == -1) continue;
                            if (trackPreciseShadows && (bo != 0 || wo != 0)) continue;
                            if (t - b.fireTime + bo <= 0 || t - fireTime + wo <= 0) {
                                bulletPassed = false;
                                continue;
                            }
                            Point2D.Double b0 = b.getLocation(t + bo);
                            Point2D.Double b1 = b.getLocation(t + 1 + bo);
                            double d0 = b0.distance(source);
                            double d1 = b1.distance(source);
                            double r0 = (t - fireTime + wo) * speed;
                            double r1 = (t - fireTime + 1 + wo) * speed;
                            if (d0 < r0 || d1 > d0) continue;
                            bulletPassed = false;
                            if (d1 > r1) continue;

                            Point2D.Double sh0 = (d0 <= r1) ? b0 : DuelGeom.circleLineSegIntercept(b0, b1, source, r1);
                            Point2D.Double sh1 = (d1 >= r0) ? b1 : DuelGeom.circleLineSegIntercept(b0, b1, source, r0);
                            if (sh0 == null || sh1 == null) continue;
                            double o0 = DuelGeom.offset(source, sh0, absoluteBearing);
                            double o1 = DuelGeom.offset(source, sh1, absoluteBearing);
                            if (trackPreciseShadows) {
                                shadow = DuelRange.fromUnsorted(o0, o1);
                            }
                            DuelRange gfr = getGFRange(DuelRange.fromUnsorted(o0, o1));
                            if (gfr.start < 0.999 || gfr.end > -0.999) {
                                if (newShadows == null) newShadows = new double[BINS.nBins];
                                int bLo = BINS.getBin(gfr.start);
                                int bHi = BINS.getBin(gfr.end);
                                for (int bin = bLo; bin <= bHi; bin++) {
                                    double bw = BINS.binWeight(gfr, bin);
                                    if (wo == bo) newShadows[bin] += (1.0 - newShadows[bin]) * bw;
                                    else newShadows[bin] += 0.5 * bw;
                                }
                            }
                        }
                    }
                    if (newShadows != null) {
                        changed = true;
                        for (int bin = 0; bin < newShadows.length; bin++) {
                            if (newShadows[bin] > 0.0) {
                                s[bin] += (1.0 - s[bin]) * newShadows[bin];
                            }
                        }
                    }
                    if (bulletPassed) break;
                }
                return changed;
            }

            DuelFoam getFoam(DuelPredictState state) {
                double r0 = (state.gameTime - fireTime) * speed;
                double r1 = r0 + speed;
                double dist = state.location.distance(source);
                if (r0 <= 0.0) return new DuelFoam(MIDAIR, null);
                if (r1 < dist - DuelGeom.MAX_BOT_HALF_WIDTH) return new DuelFoam(MIDAIR, null);
                if (r0 > dist + DuelGeom.MAX_BOT_HALF_WIDTH) return new DuelFoam(PASSED, null);

                double r0Sq = r0 * r0, r1Sq = r1 * r1;
                double x0 = state.location.x - 18.0, x1 = state.location.x + 18.0;
                double y0 = state.location.y - 18.0, y1 = state.location.y + 18.0;
                double[] xs = {x0, x1};
                double[] ys = {y0, y1};
                double maxCSq = 0.0;
                DuelRange range = new DuelRange();
                boolean hitAny = false;

                for (int i = 0; i < 2; i++) {
                    for (int j = 0; j < 2; j++) {
                        double dx = xs[i] - source.x, dy = ys[j] - source.y;
                        double cSq = dx * dx + dy * dy;
                        if (cSq >= r0Sq && cSq <= r1Sq) {
                            range.update(Utils.normalRelativeAngle(Math.atan2(dx, dy) - absoluteBearing));
                            hitAny = true;
                        }
                        if (cSq > maxCSq) maxCSq = cSq;
                    }
                }
                if (r0 > Math.sqrt(maxCSq)) return new DuelFoam(PASSED, null);

                double[] rSqs = {r0Sq, r1Sq};
                for (double rSq : rSqs) {
                    for (double y : ys) {
                        double root = rSq - sqr(y - source.y);
                        if (root >= 0.0) {
                            root = Math.sqrt(root);
                            double ax = source.x + root;
                            if (ax >= x0 && ax <= x1) {
                                range.update(Utils.normalRelativeAngle(Math.atan2(ax - source.x, y - source.y) - absoluteBearing));
                                hitAny = true;
                            }
                            double bx = source.x - root;
                            if (bx >= x0 && bx <= x1) {
                                range.update(Utils.normalRelativeAngle(Math.atan2(bx - source.x, y - source.y) - absoluteBearing));
                                hitAny = true;
                            }
                        }
                    }
                    for (double x : xs) {
                        double root = rSq - sqr(x - source.x);
                        if (root >= 0.0) {
                            root = Math.sqrt(root);
                            double ay = source.y + root;
                            if (ay >= y0 && ay <= y1) {
                                range.update(Utils.normalRelativeAngle(Math.atan2(x - source.x, ay - source.y) - absoluteBearing));
                                hitAny = true;
                            }
                            double by = source.y - root;
                            if (by >= y0 && by <= y1) {
                                range.update(Utils.normalRelativeAngle(Math.atan2(x - source.x, by - source.y) - absoluteBearing));
                                hitAny = true;
                            }
                        }
                    }
                }
                if (!hitAny) return new DuelFoam(MIDAIR, null);
                return new DuelFoam(r1 > Math.sqrt(maxCSq) ? WILL_PASS_THIS_TICK : BREAKING, range);
            }
        }

        // Feature IDs for zero-allocation array feature extraction (fast & GC-free!)
        static final int F_VIRTUALITY = 0;
        static final int F_POWER = 1;
        static final int F_BFT = 2;
        static final int F_ACCEL = 3;
        static final int F_LATVEL = 4;
        static final int F_VEL = 5;
        static final int F_VEL8 = 6;
        static final int F_ADVDIR = 7;
        static final int F_VCHANGE = 8;
        static final int F_DIRCHANGE = 9;
        static final int F_DECEL = 10;
        static final int F_DIST10 = 11;
        static final int F_DIST20 = 12;
        static final int F_MIRROR = 13;
        static final int F_ORBWALL_A = 14;
        static final int F_ORBWALL_R = 15;
        static final int F_MAEWALL_A = 16;
        static final int F_MAEWALL_R = 17;
        static final int F_STICK_A = 18;
        static final int F_STICK_R = 19;
        static final int F_STICK_A2 = 20;
        static final int F_STICK_R2 = 21;
        static final int F_STICK_A0 = 22;
        static final int F_STICK_R0 = 23;
        static final int F_SHOTS = 24;
        static final int F_DIDHIT = 25;
        static final int F_DIDCOLLIDE = 26;
        static final int F_CURGF = 27;
        static final int F_LAST_HIT_GF = 28;
        static final int F_HIT_RECENCY = 29;
        static final int F_TURN_RATE = 30;
        static final int F_DIST5 = 31;
        static final int F_ACTIVE_WAVES = 32;
        static final int NUM_DUEL_FEATS = 33;

        static class DuelWaveWithFeatures extends DuelWave {
            final DuelBotState fireState;
            final DuelBotState myState;
            final DuelBotState enemyState;
            final DuelBotState prevEnemyState;

            final double prevAbsoluteBearing;
            final int moveDirection;
            final double distance;
            final double accel;
            final double velocity;
            final double avgVelocity;
            final double relativeHeading;
            final int vChangeTimer;
            final int dirChangeTimer;
            final int decelTimer;
            final double distanceLast10;
            final double distanceLast20;
            final double mirrorOffset;
            final double orbitalWallAhead;
            final double orbitalWallReverse;
            final double maeWallAhead;
            final double maeWallReverse;
            final double stickWallAhead;
            final double stickWallReverse;
            final double stickWallAhead2;
            final double stickWallReverse2;
            final int shotsFired;
            final double virtuality;
            final double currentGF;
            final double distLast5;
            final double normTurnRate;
            double lastRealHitGF = 0.0;
            double lastHitRecency = 1.0;
            double activeRealWavesNorm = 0.0;
            final String pattern;
            final double[] nnFeats;

            DuelWaveWithFeatures(DuelField field, DuelWaves<?> waves,
                                 List<DuelBotState> myHistIn, List<DuelBotState> enHistIn,
                                 double power, boolean hasBullet) {
                super(field, myHistIn, enHistIn, power, hasBullet);
                this.fireState = myHistIn.get(0);
                Point2D.Double myNextLoc = fireState.location;
                List<DuelBotState> myHist = (myHistIn.size() > 1) ? myHistIn.subList(1, myHistIn.size()) : myHistIn;
                List<DuelBotState> enHist = (enHistIn.size() > 1) ? enHistIn.subList(1, enHistIn.size()) : enHistIn;

                this.myState = myHist.get(0);
                this.enemyState = enHist.get(0);
                this.prevEnemyState = (enHist.size() == 1) ? enemyState : enHist.get(1);

                Point2D.Double myLoc = myState.location;
                Point2D.Double enLoc = enemyState.location;

                int ticksSinceShot = hasBullet ? 0 : (int) (myState.gameTime - myState.lastFireTime);
                this.virtuality = hasBullet ? 0.0 : Math.min(
                        (int) (Math.max(myState.gunHeat, 0.0) / Math.max(0.01, field.gunCoolingRate)),
                        1 + Math.max(0, ticksSinceShot));
                this.shotsFired = myState.shotsFired;
                this.currentGF = (waves == null) ? 0.0 : waves.getCurrentGF(enemyState);

                this.prevAbsoluteBearing = DuelGeom.absBearing(myLoc, enLoc);
                this.distance = myLoc.distance(enLoc);
                this.velocity = enemyState.velocity;
                this.relativeHeading = enemyState.heading - prevAbsoluteBearing;
                this.accel = Math.abs(enemyState.velocity - prevEnemyState.velocity)
                        * (Math.abs(enemyState.velocity) < Math.abs(prevEnemyState.velocity) ? -1.0 : 1.0);

                int vcT = enHist.size();
                int dcT = enHist.size();
                int decT = enHist.size();
                int timersSet = 0;
                int mDir = (int) Math.signum(enemyState.velocity);
                double totV = 0.0, totW = 0.0, w = 1.0;
                StringBuilder pat = new StringBuilder(32);
                int lim = Math.min(71, enHist.size());
                for (int i = 0; i < lim; i++) {
                    DuelBotState es = enHist.get(i);
                    double vel = es.velocity;
                    totV += w * vel;
                    totW += w;
                    w *= 0.95;
                    if (i - 1 < vcT && i > 0 && Math.abs(vel - enHist.get(i - 1).velocity) > 0.01) {
                        vcT = i - 1;
                        timersSet++;
                    }
                    if (vel != 0.0) {
                        if (mDir == 0) mDir = (int) Math.signum(vel);
                        else if (i - 1 < dcT && (int) Math.signum(vel) != mDir) {
                            dcT = i - 1;
                            timersSet++;
                        }
                    }
                    if (i - 1 < decT && mDir != 0 && i > 0
                            && enHist.get(i - 1).velocity * mDir < vel * mDir) {
                        decT = i - 1;
                        timersSet++;
                    }
                    if (i < myHist.size()) {
                        pat.append(getPMSymbol(myHist.get(i), es));
                    }
                    if (timersSet == 3 && i > 30) break;
                }
                if (mDir == 0) mDir = 1;
                this.moveDirection = mDir;
                this.vChangeTimer = vcT;
                this.dirChangeTimer = dcT;
                this.decelTimer = decT;
                this.pattern = pat.toString();
                this.avgVelocity = totV / (totW == 0.0 ? 1.0 : totW);

                double d5 = enLoc.distance(enHist.get(Math.min(5, enHist.size() - 1)).location);
                this.distLast5 = d5;
                this.distanceLast10 = enLoc.distance(enHist.get(Math.min(12, enHist.size() - 1)).location);
                this.distanceLast20 = enLoc.distance(enHist.get(Math.min(20, enHist.size() - 1)).location);

                this.mirrorOffset = DuelGeom.offset(myNextLoc, field.center, absoluteBearing) * orbitDirection;
                double maxEsc = DuelGeom.simpleMEA(speed);
                this.orbitalWallAhead = field.orbitalWallDistance(myState, enemyState, orbitDirection, maxEsc);
                this.orbitalWallReverse = field.orbitalWallDistance(myState, enemyState, -orbitDirection, maxEsc);
                double[] inField = DuelGeom.inFieldMEA(field, myNextLoc, enLoc, speed);
                this.maeWallAhead = (orbitDirection < 0 ? inField[0] : inField[1]) / maxEsc;
                this.maeWallReverse = (orbitDirection > 0 ? inField[0] : inField[1]) / maxEsc;

                double orbH = absoluteBearing + orbitDirection * moveDirection * Math.PI * 0.5;
                this.stickWallAhead = stickDelta(field, enLoc, orbH, 1);
                this.stickWallReverse = stickDelta(field, enLoc, orbH, -1);
                this.stickWallAhead2 = stickDelta(field, enLoc, enemyState.heading, 1);
                this.stickWallReverse2 = stickDelta(field, enLoc, enemyState.heading, -1);

                // Build 23-dim Neural Network feature vector for online ResidualMLP models!
                double bft = Math.max(1.0, distance / speed);
                double latVel = velocity * Math.sin(relativeHeading);
                double advVel = -velocity * Math.cos(relativeHeading);
                double dH = Utils.normalRelativeAngle(enemyState.heading - prevEnemyState.heading);
                double maxTurn = Math.max(1e-4, DuelPhysics.maxTurn(velocity));
                this.normTurnRate = clip((dH * orbitDirection) / maxTurn, -1.0, 1.0);
                double[] nf = new double[NUM_FEATURES];
                nf[0] = clip(distance / 1000.0, 0.0, 1.5);
                nf[1] = clip(bft / 75.0, 0.0, 1.5);
                nf[2] = clip(Math.abs(latVel) / 8.0, 0.0, 1.0);
                nf[3] = clip(advVel / 8.0, -1.0, 1.0);
                nf[4] = clip(accel / 2.0, -1.0, 1.0);
                nf[5] = clip(Math.abs(prevEnemyState.velocity) / 8.0, 0.0, 1.0);
                nf[6] = clip((dH * orbitDirection) / maxTurn, -1.0, 1.0);
                nf[7] = clip(maeWallAhead, 0.0, 1.5);
                nf[8] = clip(maeWallReverse, 0.0, 1.5);
                nf[9] = clip(stickWallAhead / (Math.PI * 0.5), 0.0, 1.5);
                nf[10] = clip(Math.min(vChangeTimer, 70) / bft, 0.0, 1.5);
                nf[11] = clip(Math.min(dirChangeTimer, 70) / bft, 0.0, 1.5);
                nf[12] = clip(d5 / 40.0, 0.0, 1.0);
                nf[13] = clip(distanceLast10 / 80.0, 0.0, 1.0);
                nf[14] = clip(distanceLast20 / 160.0, 0.0, 1.0);
                nf[15] = clip(currentGF, -1.0, 1.0);
                nf[16] = clip((myState.energy - enemyState.energy) / 100.0, -1.0, 1.0);
                nf[17] = clip(power / 3.0, 0.0, 1.0);
                nf[18] = clip(Math.min(decelTimer, 70) / bft, 0.0, 1.5);
                nf[19] = clip(stickWallReverse / (Math.PI * 0.5), 0.0, 1.5);
                nf[20] = clip((moveDirection * Math.cos(relativeHeading) + 1.0) * 0.5, 0.0, 1.0);
                nf[21] = clip(virtuality / 5.0, 0.0, 1.5);
                nf[22] = clip((mirrorOffset + Math.PI) / (2.0 * Math.PI), 0.0, 1.0);
                this.nnFeats = nf;
            }

            private double stickDelta(DuelField field, Point2D.Double loc, double heading, int dir) {
                double sm = field.walkingStickSmooth(loc, heading, dir * moveDirection, dir * orbitDirection, 160.0, 18.0);
                return Math.abs(Utils.normalRelativeAngle(sm - heading));
            }

            double[] extractRawFeatureArray() {
                double bft = Math.max(1.0, distance / speed);
                double latVel = velocity * Math.sin(relativeHeading);
                double advDir = moveDirection * Math.cos(relativeHeading);
                double[] f = new double[NUM_DUEL_FEATS];
                f[F_VIRTUALITY] = virtuality / 5.0;
                f[F_POWER] = power / 3.0;
                f[F_BFT] = bft / 100.0;
                f[F_ACCEL] = Math.max(2.0 + accel, 0.0) / 2.0;
                f[F_LATVEL] = Math.abs(latVel) / 8.0;
                f[F_VEL] = Math.abs(velocity) / 8.0;
                f[F_VEL8] = Math.abs(velocity) > 7.9 ? 1.0 : 0.0;
                f[F_ADVDIR] = (advDir + 1.0) * 0.5;
                f[F_VCHANGE] = Math.min(vChangeTimer, 70) / bft;
                f[F_DIRCHANGE] = Math.min(dirChangeTimer, 70) / bft;
                f[F_DECEL] = Math.min(decelTimer, 70) / bft;
                f[F_DIST10] = distanceLast10 / 80.0;
                f[F_DIST20] = distanceLast20 / 160.0;
                f[F_MIRROR] = mirrorOffset + Math.PI;
                f[F_ORBWALL_A] = orbitalWallAhead / 1.5;
                f[F_ORBWALL_R] = orbitalWallReverse / 1.5;
                f[F_MAEWALL_A] = maeWallAhead;
                f[F_MAEWALL_R] = maeWallReverse;
                f[F_STICK_A] = stickWallAhead / (Math.PI * 0.5);
                f[F_STICK_R] = stickWallReverse / (Math.PI * 0.5);
                f[F_STICK_A2] = stickWallAhead2 / (Math.PI * 0.5);
                f[F_STICK_R2] = stickWallReverse2 / (Math.PI * 0.5);
                f[F_STICK_A0] = stickWallAhead < 0.001 ? 1.0 : 0.0;
                f[F_STICK_R0] = stickWallReverse < 0.001 ? 1.0 : 0.0;
                f[F_SHOTS] = shotsFired / 1000.0;
                f[F_DIDHIT] = didHit ? 1.0 : 0.0;
                f[F_DIDCOLLIDE] = didCollide ? 1.0 : 0.0;
                f[F_CURGF] = 0.5 * (clip(currentGF, -1.0, 1.0) + 1.0);
                f[F_LAST_HIT_GF] = 0.5 * (clip(lastRealHitGF, -1.0, 1.0) + 1.0);
                f[F_HIT_RECENCY] = clip(lastHitRecency, 0.0, 1.0);
                f[F_TURN_RATE] = 0.5 * (normTurnRate + 1.0);
                f[F_DIST5] = clip(distLast5 / 40.0, 0.0, 1.0);
                f[F_ACTIVE_WAVES] = clip(activeRealWavesNorm, 0.0, 1.0);
                return f;
            }

            static char getPMSymbol(DuelBotState shooter, DuelBotState target) {
                return (char) (target.velocity * Math.sin(target.heading - shooter.absoluteBearing(target)));
            }
        }

        static final class DuelAimWave extends DuelWaveWithFeatures {
            final DuelBullet bullet;
            final double[] expertPredGF = new double[]{Double.NaN, Double.NaN, Double.NaN, Double.NaN};
            double circPredGF = Double.NaN;
            double pifPredGF = Double.NaN;
            boolean circClean = false;
            boolean isStealthShot = false;
            boolean wasShadowShot = false;
            DuelAimWave(DuelField field, DuelWaves<?> waves, List<DuelBotState> myHist,
                        List<DuelBotState> enHist, double power, boolean hasBullet, double gunHeading) {
                super(field, waves, myHist, enHist, power, hasBullet);
                this.bullet = hasBullet ? new DuelBullet(source, gunHeading, speed, fireTime) : null;
            }
        }

        static final class DuelMoveWave extends DuelWaveWithFeatures {
            final boolean isVirtual;
            final boolean isSimulated;
            int shieldOrbitDir = 0;
            DuelMoveWave(DuelField field, DuelWaves<?> waves, List<DuelBotState> enHist,
                         List<DuelBotState> myHist, double power, boolean hasBullet,
                         boolean isVirtual, boolean isSimulated) {
                super(field, waves, enHist, myHist, power, hasBullet);
                this.isVirtual = isVirtual;
                this.isSimulated = isSimulated;
            }
        }

        static class DuelWaves<W extends DuelWave> {
            final List<W> waves = new ArrayList<>();
            final Map<W, Integer> statuses = new HashMap<>();

            void clear() { waves.clear(); statuses.clear(); }
            void add(W w) { waves.add(w); }
            void remove(W w) { waves.remove(w); statuses.remove(w); }

            List<W> getBulletWaves() {
                List<W> out = new ArrayList<>();
                for (W w : waves) if (w.hasBullet) out.add(w);
                return out;
            }

            List<W> update(DuelBotState targetState) {
                statuses.clear();
                List<W> passed = new ArrayList<>();
                for (W w : new ArrayList<>(waves)) {
                    int st = w.update(targetState);
                    statuses.put(w, st);
                    if (st == DuelWave.PASSED) {
                        waves.remove(w);
                        statuses.remove(w);
                        if (w.hitOffset < 100.0) passed.add(w);
                    }
                }
                return passed;
            }

            W closestWave(DuelPredictState st, boolean requireBullet) {
                W best = null;
                int bestT = Integer.MAX_VALUE;
                for (W w : waves) {
                    if (requireBullet && !w.hasBullet) continue;
                    if (w.getTicksUntilPasses(st) <= 0) continue;
                    int t = Math.abs(w.getTicksUntilBreak(st));
                    if (t < bestT) {
                        bestT = t;
                        best = w;
                    }
                }
                return best;
            }

            double getCurrentGF(DuelPredictState st) {
                W w = closestWave(st, false);
                return (w == null) ? 0.0 : w.getGF(st.location);
            }

            W getHitWave(double power) {
                for (W w : waves) {
                    if (!w.hasBullet) continue;
                    Integer st = statuses.get(w);
                    if (st != null && st > DuelWave.MIDAIR && Math.abs(w.power - power) < 1e-4) {
                        w.didHit = true;
                        return w;
                    }
                }
                return null;
            }

            W getBulletHitBulletWave(Point2D.Double hitLoc, double power, long time) {
                for (W w : waves) {
                    if (!w.hasBullet) continue;
                    double d = w.source.distance(hitLoc);
                    if (Math.abs(w.power - power) < 1e-4
                            && (Math.abs(d - w.speed * (time - w.fireTime - 1)) < 0.02
                                || Math.abs(d - w.speed * (time - w.fireTime - 2)) < 0.02)) {
                        w.hasBullet = false;
                        w.didCollide = true;
                        return w;
                    }
                }
                return null;
            }
        }

        static final class DuelAimWaves extends DuelWaves<DuelAimWave> {
            List<DuelBullet> getBullets() {
                List<DuelBullet> out = new ArrayList<>();
                for (DuelAimWave w : waves) {
                    if (w.hasBullet && w.bullet != null) out.add(w.bullet);
                }
                return out;
            }
        }

        static final class DuelMoveWaves extends DuelWaves<DuelMoveWave> {
            final Set<DuelMoveWave> updatedShadowWaves = new HashSet<>();

            List<DuelMoveWave> getSurfableWaves() {
                List<DuelMoveWave> out = new ArrayList<>();
                for (DuelMoveWave w : waves) {
                    Integer st = statuses.get(w);
                    if (w.hasBullet && !w.didHit && st != null && st <= DuelWave.BREAKING) {
                        out.add(w);
                    }
                }
                out.sort((a, b) -> Double.compare(
                        a.ticksUntilBreak + (b.power - a.power) / 3.01,
                        b.ticksUntilBreak));
                return out;
            }

            boolean noDangerousWavesExist() {
                for (DuelMoveWave w : getSurfableWaves()) {
                    if (!w.isVirtual) return false;
                }
                return true;
            }

            void addShadows(DuelMoveWave w, DuelBullet b) {
                if (w.addBulletShadows(b)) {
                    updatedShadowWaves.add(w);
                }
            }
        }

        static final class DuelWaveManager {
            final DuelAimWaves aimWaves = new DuelAimWaves();
            final DuelMoveWaves moveWaves = new DuelMoveWaves();

            void onRoundStart() {
                aimWaves.clear();
                moveWaves.clear();
                moveWaves.updatedShadowWaves.clear();
            }

            void onBulletHitBullet() {
                List<DuelBullet> bullets = aimWaves.getBullets();
                for (DuelMoveWave w : moveWaves.getBulletWaves()) {
                    w.shadows = new double[DuelWave.BINS.nBins];
                    moveWaves.updatedShadowWaves.add(w);
                    for (DuelBullet b : bullets) {
                        moveWaves.addShadows(w, b);
                    }
                }
            }

            void onFire(DuelBullet b) {
                for (DuelMoveWave w : moveWaves.getBulletWaves()) {
                    moveWaves.addShadows(w, b);
                }
            }

            void onEnemyFire(DuelMoveWave w) {
                for (DuelBullet b : aimWaves.getBullets()) {
                    moveWaves.addShadows(w, b);
                }
            }
        }

        static final class DuelWaveKNN<T> {
            final KdTreeManhattan<T> tree;
            final int[] featIds;
            final double[][] params;
            final double distanceScale;
            final int maxNeighbors;
            final double div;

            DuelWaveKNN(int[] featIds, double[][] params, double distScale,
                        double div, int maxNeighbors, int maxTreeSize) {
                this(featIds, params, distScale, div, maxNeighbors, maxTreeSize, false);
            }

            DuelWaveKNN(int[] featIds, double[][] params, double distScale,
                        double div, int maxNeighbors, int maxTreeSize, boolean sqrEuclid) {
                this.tree = new KdTreeManhattan<>(featIds.length, maxTreeSize, sqrEuclid);
                this.featIds = featIds;
                this.params = params;
                this.distanceScale = distScale;
                this.div = div;
                this.maxNeighbors = maxNeighbors;
            }

            void addPoint(DuelWaveWithFeatures w, T value) {
                tree.addPoint(embed(w), value);
            }

            List<KdEntry<T>> getNeighbors(DuelWaveWithFeatures w) {
                return tree.nearestNeighbor(embed(w), getNumNeighbors());
            }

            List<KdEntry<T>> getNeighbors(DuelWaveWithFeatures w, int k) {
                return tree.nearestNeighbor(embed(w), k);
            }

            int getNumNeighbors() {
                return Math.min(maxNeighbors, Math.max(5, (int) (tree.size() / div)));
            }

            boolean hasData() {
                return tree.size() > 0;
            }

            double[] embed(DuelWaveWithFeatures w) {
                double[] raw = w.extractRawFeatureArray();
                double[] emb = new double[featIds.length];
                for (int i = 0; i < featIds.length; i++) {
                    double v = raw[featIds[i]];
                    double[] p = params[i];
                    emb[i] = (p.length == 1)
                            ? p[0] * v
                            : p[0] * Math.pow(Math.max(1e-6, 1e-4 + p[1] + v), p[2]);
                }
                return emb;
            }

            double[] getWeights(List<KdEntry<T>> neighbors) {
                double[] ws = new double[neighbors.size()];
                double maxLogit = Double.NEGATIVE_INFINITY;
                for (int i = 0; i < neighbors.size(); i++) {
                    double logit = neighbors.get(i).distance * distanceScale;
                    ws[i] = logit;
                    if (logit > maxLogit) maxLogit = logit;
                }
                softmaxArray(ws, maxLogit);
                return ws;
            }
        }

        // ---------------------------------------------------------------------
        // STRATEGY (ANTI-HOT, ANTI-RAM, ANTI-MIRROR, DISABLE-AND-RAM)
        // ---------------------------------------------------------------------
        static final class DuelStrategy {
            final DuelGameState gs;
            final DuelWaveManager wm;
            final DuelField field;
            final DuelMovingAvg mirrorDist = new DuelMovingAvg(0.998);
            final DuelMovingAvg ramScore = new DuelMovingAvg(0.998);
            int antiRamCount = 0;
            int nonHeadOnHits = 0;

            boolean walkingStickSmooth;
            boolean antiRam;
            boolean antiMirror;
            boolean antiHOT = true;
            boolean tryToDisable;
            boolean ram;

            DuelStrategy(DuelGameState gs, DuelWaveManager wm, DuelField field) {
                this.gs = gs;
                this.wm = wm;
                this.field = field;
            }

            void strategize(AdvancedRobot bot) {
                DuelBotState ms = gs.myState, es = gs.enemyState;
                if (ms == null || es == null) return;

                walkingStickSmooth = (!antiHOT || bot.getRoundNum() == 0)
                        && gs.enemyHitRate.hitRateInBounds(0.0, 0.03);

                double dist = ms.distance(es);
                boolean safeWaves = wm.moveWaves.noDangerousWavesExist();
                tryToDisable = ms.energy > 3.0 && gs.enemyIsAlive && es.energy < 95.0
                        && safeWaves && es.gunHeat < -field.gunCoolingRate;
                boolean enemyDisabled = (es.energy < 0.001);
                boolean closeCantShoot = (es.energy < 0.099 && dist < 160.0);
                ram = gs.enemyIsAlive && ms.energy > 2.0 && safeWaves
                        && (enemyDisabled || closeCantShoot || (tryToDisable && es.energy < 0.03));

                double advH = -Math.cos(es.heading - ms.absoluteBearing(es));
                double advVel = es.velocity * advH;
                if (!ram && gs.gameTime > 30 && gs.enemyIsAlive) {
                    ramScore.update(advVel <= 0.0 ? 0.0 : (dist < 70.0 ? 1.0 : Math.abs(advH)));
                    antiRamCount += antiRam ? 1 : -1;
                    if (antiRamCount < 0) antiRamCount = 0;
                }
                antiRam = !ram && (ramScore.get() > 0.7 || (dist < (Math.max(advVel, 0.0) + 8.0) * 16.5));

                if (gs.gameTime > 30 && gs.enemyIsAlive) {
                    mirrorDist.update(es.location.distance(field.mirrorLocation(ms.location)));
                    antiMirror = mirrorDist.get() < 90.0;
                    walkingStickSmooth |= antiMirror;
                }
            }

            /** Adaptive safe-dominance orbital distance: stays at 650px vs competitive bots, closes cleanly vs 0%-HR bots. */
            double preferredDistance() {
                if (ram || antiRam || !gs.enemyIsAlive) return 650.0;
                double enHr = gs.enemyHitRate.getHitRate();
                // Only close to 115px against true non-shooters (zero enemy shots across entire battle so far!)
                if (!gs.enemyFiredThisRound && gs.enemyHitRate.getShots() == 0 && gs.gameTime > 125L) return 115.0;
                if (enHr < 0.025 && (antiHOT || enHr < 0.015) && gs.myState != null && gs.myState.energy > 28.0
                        && gs.enemyFiredThisRound
                        && (gs.enemyHitRate.getShots() >= 2 || gs.gameTime > 55L)) {
                    DuelBotState es = gs.enemyState;
                    double ex = es.location.x, ey = es.location.y;
                    boolean enemyNearCorner = (Math.min(ex, field.width - ex) < 120.0 && Math.min(ey, field.height - ey) < 120.0);
                    if (gs.lastEnemyBulletPower >= 2.4 || enemyNearCorner) return 405.0;
                    return 355.0;
                }
                return 650.0;
            }

            void onNonHeadOnHit(AdvancedRobot bot) {
                if (++nonHeadOnHits > (bot.getRoundNum() < 5 ? 0 : 1)) {
                    antiHOT = false;
                }
            }

            double getAntiMirrorDanger(List<DuelPredictState> states, double bulletDanger) {
                if (!antiMirror || !gs.enemyIsAlive || states.size() < 2) return 0.0;
                int ticksUntilBreak = 0;
                int idx = states.size() - 1;
                DuelPredictState es = null;
                DuelAimWave w = null;
                for (int i = 0; i < 3; i++) {
                    DuelPredictState ms = states.get(idx);
                    es = new DuelPredictState(field.mirrorLocation(ms.location), 0.0, 0.0, ms.gameTime);
                    if (w == null) {
                        w = wm.aimWaves.closestWave(es, true);
                        if (w == null || w.bullet == null) return 0.0;
                    }
                    ticksUntilBreak = w.getTicksUntilBreak(es);
                    idx = (int) clip(idx + ticksUntilBreak - 1, 1, states.size() - 1);
                }
                double bGF = w.getGF(w.bullet.heading - w.absoluteBearing);
                double eGF = w.getGF(es.location);
                return 0.75 * Math.max(-bulletDanger,
                        -Math.exp(-30.0 * Math.abs(bGF - eGF)) / (1.0 + Math.max(ticksUntilBreak, 0)));
            }
        }

        // ---------------------------------------------------------------------
        // 23-MODEL 151-BIN SURFING DANGER ESTIMATOR (ANALYTICAL + KD-TREE + RESIDUAL MLP + FLATTENERS)
        // ---------------------------------------------------------------------
        static abstract class DuelDangerModel {
            final String name;
            DuelDangerModel(String name) { this.name = name; }
            void onTurn(DuelGameState gs) {}
            void train(DuelWaveWithFeatures w) {}
            abstract double[] getDangers(DuelWaveWithFeatures w);
        }

        /** Absolute Signed-Offset Danger Model (learns CW/CCW spinning-gun sweeps like ±15° rotating turrets!). */
        static final class DuelSignedOffsetModel extends DuelDangerModel {
            final DuelGFBins bins;
            final double[] offsets = new double[30];
            int count = 0;
            int head = 0;

            DuelSignedOffsetModel(DuelGFBins bins) {
                super("SignedOffset");
                this.bins = bins;
            }

            @Override
            void train(DuelWaveWithFeatures w) {
                if (Math.abs(w.hitOffset) > 10.0) return;
                offsets[head] = w.hitOffset;
                head = (head + 1) % offsets.length;
                if (count < offsets.length) count++;
            }

            @Override
            double[] getDangers(DuelWaveWithFeatures w) {
                double[] d = new double[bins.nBins];
                if (count == 0) return d;
                for (int i = 0; i < count; i++) {
                    double gf = w.getGF(offsets[i]);
                    bins.updateBinsWithExpKernel(d, gf, 5.5, 1.0);
                }
                return d;
            }
        }

        static final class DuelHotModel extends DuelDangerModel {
            final DuelGFBins bins;
            DuelHotModel(DuelGFBins bins) { super("HOT"); this.bins = bins; }
            @Override
            double[] getDangers(DuelWaveWithFeatures w) {
                double[] d = new double[bins.nBins];
                d[bins.getBin(w.getGF(w.prevAbsoluteBearing - w.absoluteBearing))] = 1.0;
                d[bins.getBin(w.getGF(w.prevAbsoluteBearing + w.fireState.heading - w.myState.heading - w.absoluteBearing))] += 0.5;
                d[bins.getBin(w.getGF(DuelGeom.absBearing(w.myState.getNextState(0.0).location, w.enemyState.location) - w.absoluteBearing))] += 0.5;
                d[bins.getBin(w.getGF(0.0))] += 0.5;
                // Strong physical ±21.5° turret-sweep cone around HOT so PathSurfer never reverses into HOT or ±17° spinning guns!
                for (int i = 0; i < bins.nBins; i++) {
                    double gf = bins.midPoint[i];
                    double angOff = Math.abs(Utils.normalRelativeAngle(w.getBearing(gf) - w.absoluteBearing));
                    double cone = (angOff <= 0.38)
                            ? (0.58 + 0.42 * Math.exp(-(angOff * angOff) / (0.15 * 0.15)))
                            : (0.58 * Math.exp(-((angOff - 0.38) * (angOff - 0.38)) / (0.045 * 0.045)));
                    d[i] += 0.005 / (0.05 + Math.abs(gf)) + 0.48 * cone;
                }
                return d;
            }
        }

        static final class DuelCurrentGfModel extends DuelDangerModel {
            final DuelGFBins bins;
            DuelCurrentGfModel(DuelGFBins bins) { super("CurrentGF"); this.bins = bins; }
            @Override
            double[] getDangers(DuelWaveWithFeatures w) {
                double[] d = new double[bins.nBins];
                d[bins.getBin(w.currentGF)] = 1.0;
                d[bins.getBin(-w.currentGF)] = 0.5;
                return d;
            }
        }

        static final class DuelNanoLinearModel extends DuelDangerModel {
            final DuelGFBins bins;
            DuelNanoLinearModel(DuelGFBins bins) { super("NanoLinearFixedSpeed"); this.bins = bins; }
            @Override
            double[] getDangers(DuelWaveWithFeatures w) {
                double aim = w.prevAbsoluteBearing + Math.asin(clip(w.velocity * Math.sin(w.relativeHeading) / 13.0, -1.0, 1.0));
                double gf = w.getGF(aim - w.absoluteBearing);
                double[] d = new double[bins.nBins];
                bins.updateBinsWithExpKernel(d, gf, 20.0, 1.0);
                return d;
            }
        }

        static final class DuelLinearModel extends DuelDangerModel {
            final DuelGFBins bins;
            final DuelField field;
            final boolean isCircular;
            final boolean stopAtWall;
            final boolean isAveraged;

            DuelLinearModel(String name, DuelGFBins bins, DuelField field,
                            boolean isCircular, boolean stopAtWall, boolean isAveraged) {
                super(name);
                this.bins = bins;
                this.field = field;
                this.isCircular = isCircular;
                this.stopAtWall = stopAtWall;
                this.isAveraged = isAveraged;
            }

            @Override
            double[] getDangers(DuelWaveWithFeatures w) {
                double turnRate = isCircular ? Utils.normalRelativeAngle(w.enemyState.heading - w.prevEnemyState.heading) : 0.0;
                DuelPredictState ps = w.enemyState.asPredictState();
                if (isAveraged) {
                    ps = new DuelPredictState(ps.location, ps.heading, w.avgVelocity, ps.gameTime);
                }
                int ticks = 0;
                while (++ticks * w.speed < ps.distance(w.myState) && ticks < 120) {
                    ps = ps.getNextState(turnRate);
                    if (stopAtWall && !field.rect.contains(ps.location)) {
                        ps = field.wallCollisionCheck(ps);
                        break;
                    }
                }
                double aim = w.myState.absoluteBearing(ps);
                double gf = w.getGF(aim - w.absoluteBearing);
                double[] d = new double[bins.nBins];
                bins.updateBinsWithExpKernel(d, gf, 20.0, 1.0);
                return d;
            }
        }

        static final class DuelApmFlattener extends DuelDangerModel {
            private static final int MAX_HIST = 10000;
            private static final int MIN_AHEAD = 64;
            private static final int BUCKETS = 256;
            final DuelGFBins bins;
            private final char[] ring = new char[MAX_HIST];
            private final int[] headBucket = new int[BUCKETS];
            private final int[] prevLink = new int[MAX_HIST];
            private int count = 0;
            private long gameTime = 0;

            DuelApmFlattener(DuelGFBins bins) {
                super("APMFlattener");
                this.bins = bins;
                Arrays.fill(headBucket, -1);
            }

            private static int bigramHash(char c0, char c1) {
                return (((c0 & 0xFF) * 31) ^ (c1 & 0xFF)) & (BUCKETS - 1);
            }

            @Override
            void onTurn(DuelGameState gs) {
                if (gs.myState == null || gs.enemyState == null) return;
                gameTime = gs.gameTime;
                char sym = DuelWaveWithFeatures.getPMSymbol(gs.enemyState, gs.myState);
                int slot = count % MAX_HIST;
                ring[slot] = sym;
                if (count >= 1) {
                    char prevSym = ring[(count - 1) % MAX_HIST];
                    int h = bigramHash(sym, prevSym);
                    prevLink[slot] = headBucket[h];
                    headBucket[h] = count;
                } else {
                    prevLink[slot] = -1;
                }
                count++;
            }

            @Override
            double[] getDangers(DuelWaveWithFeatures w) {
                double[] d = new double[bins.nBins];
                int avail = Math.min(count, MAX_HIST);
                int pLen = (w.pattern != null) ? w.pattern.length() : 0;
                if (avail <= MIN_AHEAD + 2 || pLen < 2) return d;
                int minAgo = MIN_AHEAD + (int) Math.max(0, gameTime - w.fireTime);
                int oldestValid = count - avail + 1;
                int maxCandIdx = count - 1 - minAgo;
                if (maxCandIdx < oldestValid + 1) return d;

                int maxMatchLen = Math.min(40, pLen);
                char p0 = w.pattern.charAt(0);
                char p1 = w.pattern.charAt(1);
                int h = bigramHash(p0, p1);
                int matches = 0;
                int maxMatches = Math.min(10, avail / 10);
                int scanned = 0;
                for (int idx = headBucket[h]; idx >= oldestValid + 1 && scanned < 80 && matches < maxMatches; scanned++) {
                    if (idx <= maxCandIdx) {
                        int mLen = 0;
                        int limit = Math.min(maxMatchLen, idx - oldestValid + 1);
                        while (mLen < limit && ring[(idx - mLen) % MAX_HIST] == w.pattern.charAt(mLen)) {
                            mLen++;
                        }
                        if (mLen >= 2) {
                            double offset = 0.0;
                            double distRem = w.distance;
                            int fwd = idx;
                            while (distRem > 0.0 && fwd + 1 < count) {
                                fwd++;
                                offset += ((short) ring[fwd % MAX_HIST]) / Math.max(1.0, w.distance);
                                distRem -= w.speed;
                            }
                            matches++;
                            d[bins.getBin(w.getGF(w.prevAbsoluteBearing + offset - w.absoluteBearing))] += (double) mLen / matches;
                        }
                    }
                    int nxt = prevLink[idx % MAX_HIST];
                    if (nxt >= idx || nxt < oldestValid) break;
                    idx = nxt;
                }
                return d;
            }
        }

        static final class DuelKnnDangerModel extends DuelDangerModel {
            final DuelWaveKNN<Double> knn;
            final DuelGFBins bins;
            final double maxVirtToTrain;

            DuelKnnDangerModel(String name, DuelGFBins bins, DuelWaveKNN<Double> knn) {
                this(name, bins, knn, 1e9);
            }

            DuelKnnDangerModel(String name, DuelGFBins bins, DuelWaveKNN<Double> knn, double maxVirtToTrain) {
                super(name);
                this.bins = bins;
                this.knn = knn;
                this.maxVirtToTrain = maxVirtToTrain;
            }

            @Override
            void train(DuelWaveWithFeatures w) {
                if (maxVirtToTrain < 100.0 && !w.hasBullet && w.virtuality > maxVirtToTrain) return;
                knn.addPoint(w, w.hitGF());
            }

            @Override
            double[] getDangers(DuelWaveWithFeatures w) {
                double[] d = new double[bins.nBins];
                List<KdEntry<Double>> nbrs = knn.getNeighbors(w);
                if (nbrs.isEmpty()) return d;
                double[] ws = knn.getWeights(nbrs);
                for (int i = 0; i < nbrs.size(); i++) {
                    d[bins.getBin(nbrs.get(i).value)] += ws[i];
                }
                return d;
            }
        }

        /** Online SwiGLU-RMSNorm AdamW ResidualMLP Neural Network Surfing Danger Model. */
        static final class DuelNeuralDangerModel extends DuelDangerModel {
            final DuelGFBins bins;
            final ResidualMLP mlp;

            DuelNeuralDangerModel(DuelGFBins bins, ResidualMLP mlp) {
                super("NeuroMLP");
                this.bins = bins;
                this.mlp = mlp;
            }

            @Override
            void train(DuelWaveWithFeatures w) {
                double halfW = DuelGeom.maxHalfBotAngle(w.distance) / Math.max(0.08, Math.min(w.maePrecise[0], w.maePrecise[1]));
                mlp.trainSample(w.nnFeats, w.hitGF(), clip(halfW, 0.04, 0.14), w.didCollide ? 0.75 : 1.0, 5);
            }

            @Override
            double[] getDangers(DuelWaveWithFeatures w) {
                double[] d = new double[bins.nBins];
                if (mlp.trainSteps < 3) return d;
                double[] p47 = mlp.predict(w.nnFeats);
                for (int i = 0; i < bins.nBins; i++) {
                    double gf = bins.midPoint[i];
                    double pos = ((gf + 1.0) * 0.5) * (NUM_BINS - 1);
                    int lo = Math.max(0, Math.min(NUM_BINS - 1, (int) Math.floor(pos)));
                    int hi = Math.min(NUM_BINS - 1, lo + 1);
                    double frac = pos - lo;
                    double rawP = p47[lo] * (1.0 - frac) + p47[hi] * frac;
                    // Sharpen before DangerTracker's KERNEL_LAMBDA=13 smoothing so NeuroMLP avoids double-smoothing blur!
                    d[i] = Math.pow(Math.max(0.0, rawP), 1.55);
                }
                return d;
            }
        }

        static final class DuelApproxDangerLoc {
            double danger = Double.POSITIVE_INFINITY;
            double startGF, endGF, width;
        }

        static final class DuelDangerEstimator {
            private static final double KERNEL_LAMBDA = 13.0;
            private static final double SHADOW_DISCOUNT = 0.98;
            private static final double WEIGHT_ROLLING = 0.98;
            private static final double FORCE_ACTIVE_WEIGHT = 1.33;
            private static final double WEIGHT_POWER = 3.0;

            final DuelGFBins bins = DuelWave.BINS;
            final DuelStrategy strategy;
            final DuelHitRate hitRateTracker;
            final ResidualMLP surfNN;
            final Map<DuelMoveWave, DangerTracker> trackers = new HashMap<>();
            final List<Estimator> activeEstimators = new ArrayList<>();
            final List<Estimator> estimators = new ArrayList<>();
            final Map<String, Double> antiRamMul = new HashMap<>();

            DuelDangerEstimator(DuelStrategy strategy, DuelHitRate hitRateTracker, DuelField field) {
                this.strategy = strategy;
                this.hitRateTracker = hitRateTracker;
                this.surfNN = new ResidualMLP(NUM_FEATURES, 28, 20, NUM_BINS, 0.014, 0.80, 1.5e-4, 0x5EED1234L);

                // Analytical models
                estimators.add(new Estimator(new DuelHotModel(bins), 0.0, 1.0, 1.10, true));
                estimators.add(new Estimator(new DuelSignedOffsetModel(bins), 0.0, 0.25, 2.8, true));
                estimators.add(new Estimator(new DuelLinearModel("Linear", bins, field, false, false, false), 0.0, 0.07, 0.15, true));
                estimators.add(new Estimator(new DuelLinearModel("LinearWithWalls", bins, field, false, true, false), 0.0, 0.07, 0.3, true));
                estimators.add(new Estimator(new DuelLinearModel("Circular", bins, field, true, true, false), 0.0, 0.07, 0.25, true));
                estimators.add(new Estimator(new DuelLinearModel("AvgLinear", bins, field, false, false, true), 1.0, 1.0, 0.3, true));
                estimators.add(new Estimator(new DuelNanoLinearModel(bins), 0.0, 0.07, 0.2, true));
                estimators.add(new Estimator(new DuelCurrentGfModel(bins), 1.0, 1.0, 0.3, true));

                // Diverse offline-tuned Manhattan KD-Tree Surfing models (full accuracy + rebuild keeps trees compact)
                estimators.add(new Estimator(knnM("Simple",
                        new int[]{F_BFT, F_VEL, F_LATVEL, F_ADVDIR, F_MAEWALL_A},
                        new double[][]{{0.5}, {2}, {6}, {1}, {2}}, -2.0, 2.0, 50, 3000), 0.0, 1.0, 0.75, true));
                estimators.add(new Estimator(knnM("Simple2",
                        new int[]{F_BFT, F_ACCEL, F_VEL, F_ADVDIR, F_MAEWALL_A, F_STICK_A},
                        new double[][]{{1}, {1}, {2}, {1}, {1}, {1}}, -0.5, 2.0, 50, 3000), 0.06, 1.0, 0.75, true));
                estimators.add(new Estimator(knnM("Thorn",
                        new int[]{F_BFT, F_ACCEL, F_VEL, F_ORBWALL_A, F_ORBWALL_R, F_MAEWALL_A, F_MAEWALL_R, F_SHOTS},
                        new double[][]{{10.3438}, {1.6888}, {2.1116}, {1.7250}, {0.9364}, {1.4386}, {2.1662}, {3.1504}}, -1.6325, 2.0, 50, 3000), 0.06, 1.0, 2.0, true));
                estimators.add(new Estimator(knnM("Druss",
                        new int[]{F_BFT, F_ACCEL, F_VEL, F_LATVEL, F_ADVDIR, F_VCHANGE, F_DECEL, F_DIST10, F_MAEWALL_A, F_MAEWALL_R, F_STICK_A, F_STICK_R, F_SHOTS},
                        new double[][]{{7.4265}, {3.2607}, {0.3331}, {3.0054}, {4.5670}, {0.6459}, {2.3745}, {2.8849}, {4.1025}, {1.2191}, {0.1208}, {0.3755}, {0.5554}}, -0.2199, 2.0, 50, 3000), 0.08, 1.0, 2.0, true));
                estimators.add(new Estimator(knnM("Diamond",
                        new int[]{F_BFT, F_ACCEL, F_LATVEL, F_ADVDIR, F_VCHANGE, F_ORBWALL_A, F_ORBWALL_R, F_MAEWALL_A, F_MAEWALL_R, F_SHOTS},
                        new double[][]{{10.4572}, {1.5877}, {0.2986}, {6.1020}, {3.0055}, {2.1124}, {2.6054}, {2.5548}, {2.0901}, {0.3814}}, -0.4383, 2.0, 50, 3000), 0.07, 1.0, 1.5, true));
                estimators.add(new Estimator(knnM("Komarious",
                        new int[]{F_BFT, F_ACCEL, F_LATVEL, F_ADVDIR, F_VCHANGE, F_ORBWALL_A, F_ORBWALL_R, F_STICK_A, F_STICK_R, F_SHOTS},
                        new double[][]{{2.2555}, {1.6461}, {2.4056}, {2.4558}, {2.4851}, {2.9594}, {1.4271}, {1.6963}, {1.8807}, {4.0817}}, -1.0133, 2.0, 50, 3000), 0.05, 1.0, 1.0, true));
                estimators.add(new Estimator(knnM("Splinter",
                        new int[]{F_BFT, F_LATVEL, F_MAEWALL_A},
                        new double[][]{{5.5207}, {2.1004}, {0.9032}}, -2.7087, 2.0, 50, 3000), 0.0, 1.0, 0.5, true));
                estimators.add(new Estimator(knnM("WaveShark",
                        new int[]{F_BFT, F_ACCEL, F_LATVEL, F_ADVDIR, F_DIRCHANGE, F_DECEL, F_DIST20, F_ORBWALL_A, F_ORBWALL_R, F_MAEWALL_A, F_MAEWALL_R},
                        new double[][]{{4.7128}, {2.9091}, {3.6226}, {1.7127}, {1.6968}, {3.5238}, {0.9638}, {1.0648}, {0.7448}, {2.4531}, {1.1200}}, -0.1762, 2.0, 50, 3000), 0.03, 1.0, 3.5, true));
                estimators.add(new Estimator(knnM("MicroAspid",
                        new int[]{F_BFT, F_ACCEL, F_LATVEL, F_VCHANGE, F_DECEL, F_ORBWALL_A, F_ORBWALL_R, F_STICK_A, F_STICK_R},
                        new double[][]{{7.0838}, {0.0026}, {5.4960}, {1.7377}, {1.1942}, {0.4861}, {0.4431}, {2.5026}, {1.7946}}, -0.1865, 2.0, 50, 3000), 0.03, 1.0, 1.5, true));
                estimators.add(new Estimator(knnM("Sedan",
                        new int[]{F_BFT, F_ACCEL, F_LATVEL, F_MAEWALL_A, F_SHOTS},
                        new double[][]{{7.8667}, {0.7579}, {1.3128}, {1.1977}, {3.9877}}, -2.4324, 2.0, 50, 3000), 0.08, 1.0, 1.5, true));

                // Fast-window gun-switch surfing models (rapidly lock onto mid-match Main -> AntiSurfer switches!)
                estimators.add(new Estimator(knnM("FastSurf1",
                        new int[]{F_BFT, F_ACCEL, F_VEL, F_LATVEL, F_ADVDIR, F_MAEWALL_A, F_MAEWALL_R, F_DECEL},
                        new double[][]{{6.5}, {2.4}, {1.6}, {3.2}, {2.2}, {2.4}, {1.4}, {2.0}}, -0.85, 2.0, 16, 40), 0.04, 1.0, 2.0, true));
                estimators.add(new Estimator(knnM("FastSurf2",
                        new int[]{F_BFT, F_ACCEL, F_VEL, F_LATVEL, F_ADVDIR, F_VCHANGE, F_DIRCHANGE, F_DECEL, F_MAEWALL_A, F_MAEWALL_R, F_STICK_A, F_SHOTS},
                        new double[][]{{6.0}, {2.2}, {1.4}, {3.0}, {2.4}, {1.5}, {1.6}, {2.0}, {2.6}, {1.5}, {1.0}, {1.2}}, -0.45, 2.0, 28, 110), 0.04, 1.0, 2.0, true));

                // Online Mini-Batch Adam ResidualMLP Neural Network Surfing Estimator!
                estimators.add(new Estimator(new DuelNeuralDangerModel(bins, surfNN), 0.05, 1.0, 1.25, true));

                // Real-Wave-Matched & Deep 17D Anti-AntiSurfer Flatteners (right-sized for fast RoboRumble CPU & low heap!)
                estimators.add(new Estimator(knnM("DeepAntiSurfFlattener",
                        new int[]{F_VIRTUALITY, F_BFT, F_ACCEL, F_VEL, F_VEL8, F_ADVDIR, F_DIRCHANGE, F_DECEL,
                                F_DIST10, F_MIRROR, F_MAEWALL_A, F_MAEWALL_R, F_STICK_A, F_STICK_R, F_STICK_A2,
                                F_DIDHIT, F_DIDCOLLIDE},
                        new double[][]{
                                {0.9153, 0.0360, 0.6818}, {3.7350, 0.0171, 1.5420}, {5.2902, 0.3806, 0.2463},
                                {1.3547, 0.4297, 0.4006}, {0.3843, 0.1186, 0.8882}, {0.6976, 0.6359, 1.6764},
                                {0.7867, 0.0168, 0.1116}, {1.4397, 0.0128, 0.2504}, {0.0669, 0.5042, 0.7368},
                                {0.0610, 0.1139, 1.0781}, {2.3476, 0.3259, 1.3857}, {1.3820, 0.3746, 1.3689},
                                {0.3754, 0.7164, 0.5154}, {0.4717, 0.0613, 1.2691}, {0.8256, 0.0157, 0.3642},
                                {2.1621, 0.1432, 1.1444}, {0.8559, 0.8645, 1.8590}},
                        -0.8611, 5.0, 88, 14000), 0.06, 1.0, 4.0, false));
                estimators.add(new Estimator(knnM("RealFlattenerMed",
                        new int[]{F_BFT, F_ACCEL, F_VEL, F_VEL8, F_ADVDIR, F_DIRCHANGE, F_DECEL, F_DIST10, F_MAEWALL_A, F_MAEWALL_R, F_STICK_A, F_STICK_R},
                        new double[][]{{4.2}, {2.4}, {1.5}, {0.6}, {1.4}, {1.2}, {1.4}, {0.8}, {2.4}, {1.4}, {0.8}, {0.8}}, -0.65, 4.0, 50, 4500, 1.05), 0.05, 1.0, 3.2, false));
                estimators.add(new Estimator(knnM("DeepMainFlattener",
                        new int[]{F_POWER, F_VIRTUALITY, F_BFT, F_ACCEL, F_VEL, F_ADVDIR, F_DIRCHANGE, F_DECEL,
                                F_DIST20, F_MIRROR, F_MAEWALL_A, F_MAEWALL_R, F_STICK_A, F_STICK_R, F_SHOTS},
                        new double[][]{{0.8}, {0.9}, {3.8}, {4.5}, {1.5}, {1.1}, {0.8}, {0.7},
                                {0.6}, {0.5}, {2.3}, {1.1}, {1.8}, {0.7}, {0.7}}, -0.65, 5.0, 72, 10000), 0.06, 1.0, 2.6, false));

                // 5 Diverse Flattener KD-Tree models (including FastFlattener) + Zero-Allocation Symbolic APM Flattener
                estimators.add(new Estimator(knnM("FastFlattener",
                        new int[]{F_VIRTUALITY, F_BFT, F_ACCEL, F_VEL, F_ADVDIR, F_DIRCHANGE, F_MAEWALL_A, F_MAEWALL_R},
                        new double[][]{{2.2}, {3.8}, {1.6}, {2.4}, {2.4}, {1.1}, {2.4}, {1.2}}, -0.45, 4.0, 24, 350), 0.04, 1.0, 2.2, false));
                estimators.add(new Estimator(knnM("Flattener1",
                        new int[]{F_VIRTUALITY, F_BFT, F_ACCEL, F_VEL, F_MAEWALL_A, F_SHOTS},
                        new double[][]{{2.8498}, {3.2063}, {2.8554}, {4.0240}, {6.0501}, {3.9666}}, -0.0956, 5.0, 50, 4500), 0.09, 1.0, 2.0, false));
                estimators.add(new Estimator(knnM("Flattener2",
                        new int[]{F_VIRTUALITY, F_BFT, F_ACCEL, F_VEL, F_ADVDIR, F_MAEWALL_A, F_MAEWALL_R, F_STICK_A, F_SHOTS},
                        new double[][]{{2.7282}, {2.8465}, {1.3839}, {5.0453}, {3.4051}, {2.1750}, {1.2043}, {1.7921}, {5.7242}}, -0.1651, 5.0, 50, 4500), 0.09, 1.0, 2.0, false));
                estimators.add(new Estimator(knnM("Flattener3",
                        new int[]{F_VIRTUALITY, F_BFT, F_ACCEL, F_VEL, F_ADVDIR, F_DIRCHANGE, F_MAEWALL_A, F_MAEWALL_R, F_STICK_A, F_STICK_R, F_SHOTS},
                        new double[][]{{2.1865}, {4.9589}, {0.8323}, {1.0450}, {2.2741}, {0.6626}, {0.7798}, {0.7008}, {1.3206}, {1.2121}, {2.0052}}, -0.6058, 5.0, 50, 4500), 0.02, 1.0, 2.5, false));
                estimators.add(new Estimator(knnM("Flattener4",
                        new int[]{F_VIRTUALITY, F_BFT, F_ACCEL, F_VEL, F_ADVDIR, F_DIRCHANGE, F_MAEWALL_A, F_MAEWALL_R, F_SHOTS},
                        new double[][]{{2.1167}, {2.3384}, {0.5146}, {1.5453}, {2.2296}, {1.0241}, {2.3923}, {1.1432}, {4.4724}}, -0.5052, 5.0, 50, 4500), 0.02, 1.0, 3.0, false));
                estimators.add(new Estimator(new DuelApmFlattener(bins), 0.06, 1.0, 0.5, false));

                antiRamMul.put("Circular", 1.0);
                antiRamMul.put("Linear", 1.0);
                antiRamMul.put("Sedan", 1.0);
                antiRamMul.put("NanoLinearFixedSpeed", 0.5);
            }

            private DuelKnnDangerModel knnM(String name, int[] feats, double[][] params,
                                            double distScale, double div, int maxK, int maxTree) {
                return new DuelKnnDangerModel(name, bins, new DuelWaveKNN<>(feats, params, distScale, div, maxK, maxTree));
            }

            private DuelKnnDangerModel knnM(String name, int[] feats, double[][] params,
                                            double distScale, double div, int maxK, int maxTree, double maxVirt) {
                return new DuelKnnDangerModel(name, bins, new DuelWaveKNN<>(feats, params, distScale, div, maxK, maxTree), maxVirt);
            }

            String topEstimatorSummary() {
                Estimator best = null;
                double bv = -1.0;
                for (Estimator e : activeEstimators) {
                    double v = e.weight * e.multiplier;
                    if (v > bv) { bv = v; best = e; }
                }
                return (best == null) ? "Init" : String.format("%s (%.0f%%)", best.model.name, best.weight * 100.0);
            }

            void onTurn(DuelGameState gs, DuelMoveWaves moveWaves) {
                List<DuelMoveWave> surfable = moveWaves.getSurfableWaves();
                Set<DuelMoveWave> surfSet = new HashSet<>(surfable);
                trackers.keySet().removeIf(w -> !surfSet.contains(w));
                for (DangerTracker dt : trackers.values()) {
                    dt.rangeDangers.clear();
                }
                for (DuelMoveWave w : moveWaves.updatedShadowWaves) {
                    DangerTracker dt = trackers.get(w);
                    if (dt != null) dt.onUpdatedShadow();
                }
                moveWaves.updatedShadowWaves.clear();
                for (Estimator e : estimators) {
                    e.model.onTurn(gs);
                }
                setActiveEstimators();
            }

            void onSeeBullet(DuelMoveWave w) {
                int guard = strategy.gs.cpuGuardLevel;
                for (Estimator e : estimators) {
                    if (guard >= 2 && !activeEstimators.contains(e)) continue;
                    e.updateWeightingStats(w);
                }
                for (Estimator e : estimators) {
                    if (e.isHitModel) {
                        if (guard >= 2 && !activeEstimators.contains(e)) continue;
                        e.model.train(w);
                        for (Map.Entry<DuelMoveWave, DangerTracker> ent : trackers.entrySet()) {
                            if (ent.getKey() != w && !ent.getKey().isVirtual) {
                                ent.getValue().onUpdatedEstimator(e);
                            }
                        }
                    }
                }
            }

            void onVisit(DuelMoveWave w) {
                int guard = strategy.gs.cpuGuardLevel;
                if (guard >= 2 && (strategy.gs.gameTime & 3L) != 0L) return;
                if (guard == 1 && (strategy.gs.gameTime & 1L) != 0L) return;
                for (Estimator e : estimators) {
                    if (!e.isHitModel) {
                        e.model.train(w);
                    }
                }
            }

            private DangerTracker getTracker(DuelMoveWave w) {
                DangerTracker dt = trackers.get(w);
                if (dt == null) {
                    dt = new DangerTracker(w);
                    trackers.put(w, dt);
                }
                return dt;
            }

            double[] getDangers(DuelMoveWave w) {
                return getTracker(w).getDangers();
            }

            double[] getDangersWithoutShadows(DuelMoveWave w) {
                getDangers(w);
                double[] d = getTracker(w).combinedDangers.clone();
                normalizeArray(d);
                return d;
            }

            double getDanger(DuelMoveWave w, DuelRange gfRange) {
                DangerTracker dt = getTracker(w);
                Double cached = dt.rangeDangers.get(gfRange);
                if (cached != null) return cached;

                DuelRange alreadyHit = !w.visitOffsetRange.isEmpty() ? w.hitGFRange() : null;
                double[] dangers = getDangers(w);
                double danger = 0.0;
                int b0 = bins.getBin(gfRange.start);
                int b1 = bins.getBin(gfRange.end);
                for (int bin = b0; bin <= b1; bin++) {
                    double bw = bins.binWeight(gfRange, bin);
                    if (alreadyHit != null && alreadyHit.start < bins.upperGF[bin] && alreadyHit.end > bins.lowerGF[bin]) {
                        bw *= (1.0 - bins.binWeight(alreadyHit, bin));
                    }
                    danger += dangers[bin] * bw;
                }
                danger = Math.max(0.0, danger);
                dt.rangeDangers.put(gfRange, danger);
                return danger;
            }

            double getApproximateDanger(DuelMoveWave w, Point2D.Double loc) {
                double halfW = DuelGeom.maxHalfBotAngle(w.source.distance(loc))
                        / Math.max(0.05, Math.min(w.maePrecise[0], w.maePrecise[1]));
                int halfBins = Math.max(1, (int) Math.ceil(halfW / bins.binWidth));
                int bin = bins.getBin(w.getGF(loc));
                double[] d = getDangers(w);
                double sum = 0.0;
                int lo = Math.max(0, bin - halfBins);
                int hi = Math.min(bins.nBins - 1, bin + halfBins);
                for (int i = lo; i <= hi; i++) sum += d[i];
                return sum * halfW / (halfBins * bins.binWidth);
            }

            DuelApproxDangerLoc getBestApproximateDanger(DuelMoveWave w, double dist, DuelRange range) {
                double width = DuelGeom.maxBotAngle(dist) / Math.max(0.05, Math.min(w.maePrecise[0], w.maePrecise[1]));
                int widthBins = Math.max(1, (int) Math.ceil(width / bins.binWidth));
                int startBin = Math.max(0, bins.getBin(range.start) - widthBins / 2);
                int endBin = Math.min(bins.nBins - 1, bins.getBin(range.end) + widthBins / 2);
                double[] d = getDangers(w);
                DuelApproxDangerLoc loc = new DuelApproxDangerLoc();
                int locEnd = endBin;
                double cur = 0.0;
                for (int i = startBin; i <= endBin; i++) {
                    cur += d[i];
                    if (i >= startBin + widthBins) cur -= d[i - widthBins];
                    if ((i >= startBin + widthBins || i == endBin) && cur < loc.danger) {
                        loc.danger = cur;
                        locEnd = i;
                    }
                }
                loc.startGF = bins.lowerGF[Math.max(0, locEnd - widthBins)];
                loc.endGF = bins.upperGF[locEnd];
                loc.width = width;
                loc.danger *= width / (widthBins * bins.binWidth);
                return loc;
            }

            private void setActiveEstimators() {
                setWeights(estimators);
                boolean changed = false;
                for (Estimator e : estimators) {
                    boolean act = e.isActive();
                    boolean in = activeEstimators.contains(e);
                    if (act && !in) { activeEstimators.add(e); changed = true; }
                    else if (!act && in) { activeEstimators.remove(e); changed = true; }
                }
                int guard = strategy.gs.cpuGuardLevel;
                if (guard >= 1) {
                    int maxAct = (guard >= 2) ? 2 : 4;
                    if (activeEstimators.size() > maxAct) {
                        activeEstimators.sort((a, b) -> Double.compare(b.weight * b.multiplier, a.weight * a.multiplier));
                        while (activeEstimators.size() > maxAct) {
                            activeEstimators.remove(activeEstimators.size() - 1);
                            changed = true;
                        }
                    }
                }
                setWeights(activeEstimators);
                if (changed) {
                    for (DangerTracker dt : trackers.values()) dt.onActiveChanged();
                }
            }

            private void setWeights(List<Estimator> list) {
                double tot = 0.0;
                for (Estimator e : list) tot += e.getUnnormalizedWeight();
                if (tot <= 1e-12) tot = 1.0;
                for (Estimator e : list) e.weight = e.getUnnormalizedWeight() / tot;
            }

            private final class DangerTracker {
                final DuelMoveWave w;
                final Map<Estimator, double[]> estDangers = new HashMap<>();
                final Map<DuelRange, Double> rangeDangers = new HashMap<>();
                double[] combinedDangers;
                double[] shadowedDangers;

                DangerTracker(DuelMoveWave w) { this.w = w; }

                double[] getDangers() {
                    if (shadowedDangers != null) return shadowedDangers;
                    if (combinedDangers == null) {
                        double[] unsmoothed = w.isVirtual
                                ? aggregate(true)
                                : addArr(aggregate(true), aggregate(false));
                        combinedDangers = new double[bins.nBins];
                        for (int i = 0; i < bins.nBins; i++) {
                            if (unsmoothed[i] > 0.0) {
                                bins.updateBinsWithExpKernel(combinedDangers, bins.midPoint[i], KERNEL_LAMBDA, unsmoothed[i]);
                            }
                        }
                    }
                    if (w.shadows == null) {
                        shadowedDangers = combinedDangers;
                    } else {
                        shadowedDangers = new double[bins.nBins];
                        for (int i = 0; i < bins.nBins; i++) {
                            shadowedDangers[i] = (1.0 - w.shadows[i] * SHADOW_DISCOUNT) * combinedDangers[i];
                        }
                    }
                    normalizeArray(shadowedDangers);
                    return shadowedDangers;
                }

                private double[] addArr(double[] a, double[] b) {
                    double[] c = new double[a.length];
                    for (int i = 0; i < a.length; i++) c[i] = a[i] + b[i];
                    return c;
                }

                private double[] aggregate(boolean useHitModels) {
                    double[] out = new double[bins.nBins];
                    for (Estimator e : activeEstimators) {
                        if (e.isHitModel != useHitModels) continue;
                        if (strategy.antiRam) {
                            Double am = antiRamMul.get(e.model.name);
                            if (am == null) continue;
                            if (w.isSimulated && !e.model.name.equals("Circular") && !e.model.name.equals("NanoLinearFixedSpeed")) {
                                continue;
                            }
                            double[] ds = getEstDangers(e);
                            double scale = e.weight * am;
                            for (int i = 0; i < ds.length; i++) out[i] += ds[i] * scale;
                        } else {
                            double mul = e.multiplier;
                            if (strategy.antiHOT) {
                                String mn = e.model.name;
                                if (mn.equals("HOT")) {
                                    mul *= 4.5;
                                } else if (mn.equals("Linear") || mn.equals("LinearWithWalls")
                                        || mn.equals("Circular") || mn.equals("NanoLinearFixedSpeed")) {
                                    // Never flee GF=+1.0 back into HOT / ±19° turret-sweep cones before enemy proves it leads shots!
                                    mul *= (hitRateTracker.getHitRate() < 0.025 ? 0.0 : 0.15);
                                }
                            }
                            double[] ds = getEstDangers(e);
                            double scale = e.weight * mul;
                            for (int i = 0; i < ds.length; i++) out[i] += ds[i] * scale;
                        }
                    }
                    return out;
                }

                double[] getEstDangers(Estimator e) {
                    double[] d = estDangers.get(e);
                    if (d != null) return d;
                    d = e.model.getDangers(w);
                    normalizeArray(d);
                    estDangers.put(e, d);
                    return d;
                }

                void onUpdatedShadow() { shadowedDangers = null; }
                void onActiveChanged() { shadowedDangers = null; combinedDangers = null; }
                void onUpdatedEstimator(Estimator e) {
                    if (estDangers.containsKey(e)) {
                        shadowedDangers = null;
                        combinedDangers = null;
                        estDangers.remove(e);
                    }
                }
            }

            private final class Estimator {
                final DuelDangerModel model;
                final boolean isHitModel;
                final double minHR, maxHR, multiplier;
                final DuelMovingAvg avgDanger = new DuelMovingAvg(WEIGHT_ROLLING);
                int hits = 0;
                double weight = 0.0;

                Estimator(DuelDangerModel model, double minHR, double maxHR, double mul, boolean isHit) {
                    this.model = model;
                    this.minHR = minHR;
                    this.maxHR = maxHR;
                    this.multiplier = mul;
                    this.isHitModel = isHit;
                }

                void updateWeightingStats(DuelMoveWave w) {
                    if (hits > 0) {
                        double[] ds = getTracker(w).getEstDangers(this);
                        double est = 1e-4;
                        double halfW = DuelGeom.maxHalfBotAngle(w.distance)
                                / Math.max(0.05, (w.hitOffset * w.orbitDirection > 0.0) ? w.maePrecise[1] : w.maePrecise[0]);
                        double hgf = w.hitGF();
                        DuelRange gfr = new DuelRange(Math.max(-0.999, hgf - halfW), Math.min(0.999, hgf + halfW));
                        int hBin = bins.getBin(hgf);
                        int maxDiff = bins.expKernelWidth(KERNEL_LAMBDA);
                        int minBin = Math.max(0, Math.min(bins.getBin(gfr.start), hBin - maxDiff));
                        int maxBin = Math.min(bins.nBins - 1, Math.max(bins.getBin(gfr.end), hBin + maxDiff));
                        for (int b = minBin; b <= maxBin; b++) {
                            if (ds[b] > 0.0) {
                                est += bins.binWeight(gfr, b) * ds[b];
                                double dist = Math.abs(b - hBin) * bins.binWidth;
                                est += 2.0 * Math.exp(dist * -KERNEL_LAMBDA) * ds[b];
                            }
                        }
                        avgDanger.update(est);
                    }
                    hits++;
                }

                boolean isActive() {
                    if (strategy.antiRam) return antiRamMul.containsKey(model.name);
                    return hitRateTracker.hitRateInBounds(minHR, maxHR)
                            || weight > FORCE_ACTIVE_WEIGHT / estimators.size();
                }

                double getUnnormalizedWeight() {
                    return (hits <= 1) ? 1.0 : Math.pow(avgDanger.get(), WEIGHT_POWER);
                }
            }
        }

        // ---------------------------------------------------------------------
        // PRECOMPUTED 3D KD-TREE GOTO PATH LIBRARY (EXACT POCKET SURFING)
        // ---------------------------------------------------------------------
        static final class DuelPaths {
            static final List<Integer> FORWARD_PATH = Collections.singletonList(1);
            static final List<Integer> BACKWARD_PATH = Collections.singletonList(-1);
            static final List<Integer> HALT_PATH = Collections.singletonList(0);

            private static final int MAX_LEN = 50;
            private static final double VEL_STEP = 0.5;
            private static final double VEL_DIST_SCALE = 3.0;
            private final List<List<KdTreeManhattan<List<Integer>>>> pathTrees = new ArrayList<>();
            private final Random rng = new Random(20261219L);

            DuelPaths() {
                for (double v = 0.0; v < 8.001; v += VEL_STEP) {
                    List<KdTreeManhattan<List<Integer>>> vt = new ArrayList<>(MAX_LEN);
                    for (int i = 0; i < MAX_LEN; i++) {
                        vt.add(new KdTreeManhattan<>(3, 0));
                    }
                    addPaths(1, v, 0.0, new ArrayList<>(), vt, false);
                    addPaths(0, v, 0.0, new ArrayList<>(), vt, false);
                    addPaths(-1, v, 0.0, new ArrayList<>(), vt, false);
                    pathTrees.add(vt);
                }
            }

            private void addPaths(int dir, double vel, double dist, List<Integer> path,
                                  List<KdTreeManhattan<List<Integer>>> trees, boolean changed) {
                if (path.size() == MAX_LEN) return;
                if (!changed) {
                    addPaths(dir == 1 ? -1 : dir + 1, vel, dist, new ArrayList<>(path), trees, true);
                    addPaths(dir == -1 ? 1 : dir - 1, vel, dist, new ArrayList<>(path), trees, true);
                }
                path.add((Math.abs(vel) > 1.99 && vel * dir < 0.0) ? 0 : dir);
                vel = DuelPhysics.nextVelocity(vel, dir);
                dist += vel;
                trees.get(path.size() - 1).addPoint(new double[]{vel * VEL_DIST_SCALE, dist, rng.nextDouble()}, path);
                addPaths(dir, vel, dist, new ArrayList<>(path), trees, changed);
            }

            List<Integer> getMatchingPath(double vel, int ticks, double targetDist, double targetEndVel) {
                int rev = (vel < 0.0) ? -1 : 1;
                int vIdx = (int) clip(Math.floor(rev * vel / VEL_STEP), 0, pathTrees.size() - 1);
                int tIdx = (int) clip(ticks - 1, 0, MAX_LEN - 1);
                List<KdEntry<List<Integer>>> res = pathTrees.get(vIdx).get(tIdx).nearestNeighbor(
                        new double[]{VEL_DIST_SCALE * rev * targetEndVel, rev * targetDist, rng.nextDouble()}, 1);
                if (res.isEmpty()) return FORWARD_PATH;
                List<Integer> p = res.get(0).value;
                if (rev == 1) return p;
                List<Integer> neg = new ArrayList<>(p.size());
                for (int d : p) neg.add(-d);
                return neg;
            }
        }

        // ---------------------------------------------------------------------
        // EXACT PHYSICS SIMULATION & 3-WAVE A* GOTO PATH SURFER
        // ---------------------------------------------------------------------
        static final class DuelSimulation {
            final DuelGameState gs;
            final DuelStrategy strategy;
            final DuelField field;
            final int antiRamSide;
            final List<DuelPredictState> states;
            final List<DuelMoveWave> waves;
            final Map<DuelMoveWave, DuelRange> visitOffsetRanges;
            final List<Integer> path;
            final List<Double> travelDistances;
            final int startTick;
            final int pathStart;
            final double enemyTurn;

            boolean enemyFired;
            DuelPredictState predEnemy;
            List<Integer> extension;

            DuelSimulation(DuelStrategy strategy, DuelField field, List<DuelMoveWave> waves) {
                this.strategy = strategy;
                this.gs = strategy.gs;
                this.field = field;
                this.waves = new ArrayList<>(waves);
                this.antiRamSide = 1;
                this.startTick = 0;
                this.pathStart = 0;
                this.states = new ArrayList<>();
                this.states.add(gs.myState.asPredictState());
                this.travelDistances = new ArrayList<>();
                this.travelDistances.add(0.0);
                this.visitOffsetRanges = new HashMap<>();
                this.path = new ArrayList<>();
                this.predEnemy = gs.enemyState.asPredictState();
                this.enemyTurn = Utils.normalRelativeAngle(gs.enemyState.heading - gs.getEnemyState(-1).heading);
            }

            DuelSimulation(DuelSimulation parent, List<Integer> ext, int antiRamSide) {
                this.strategy = parent.strategy;
                this.gs = parent.gs;
                this.field = parent.field;
                this.antiRamSide = antiRamSide;
                this.waves = new ArrayList<>(parent.waves);
                this.states = new ArrayList<>(parent.states);
                this.travelDistances = new ArrayList<>(parent.travelDistances);
                this.visitOffsetRanges = new HashMap<>();
                for (Map.Entry<DuelMoveWave, DuelRange> e : parent.visitOffsetRanges.entrySet()) {
                    this.visitOffsetRanges.put(e.getKey(), new DuelRange(e.getValue()));
                }
                this.path = new ArrayList<>(parent.path);
                this.path.addAll(ext);
                this.startTick = parent.states.size() - 1;
                this.pathStart = parent.path.size();
                this.enemyFired = parent.enemyFired;
                this.enemyTurn = parent.enemyTurn;
                this.predEnemy = parent.predEnemy;
            }

            void simulate(DuelMoveWave surfWave, boolean precise, boolean simFutureWaves) {
                DuelPredictState st = states.get(states.size() - 1);
                int tick = 0;
                int dir = 0;
                int nzDir = 0;
                double distTrav = 0.0;
                boolean passed = (surfWave == null);

                boolean predRammer = strategy.antiRam && gs.enemyIsAlive && precise;
                boolean iCollided = gs.lastCollideTime == gs.gameTime;
                boolean enCollided = gs.lastEnemyCollideTime == gs.gameTime;

                List<DuelBotState> myHist = simFutureWaves ? new ArrayList<>(gs.myHistory) : null;
                List<DuelBotState> enHist = simFutureWaves ? new ArrayList<>(gs.enemyHistory) : null;

                int noWaveTicks = strategy.ram ? (int) (st.distance(predEnemy) / 20.0) : (predRammer ? 20 : 5);
                int safety = 0;

                while ((!passed || (tick < noWaveTicks && waves.size() <= (surfWave == null ? 0 : 1))) && safety++ < 95) {
                    tick = (int) (st.gameTime - states.get(0).gameTime);
                    if (tick < path.size()) {
                        dir = path.get(tick);
                        if (dir != 0) nzDir = dir;
                    } else {
                        path.add(dir);
                    }
                    if (Math.abs(st.velocity) > 1.99 && st.velocity * dir < 0.0) {
                        path.set(tick, 0);
                    }

                    if (predRammer) {
                        DuelPredictState ne = simulateRammer(st, predEnemy, enCollided, field);
                        if (enCollided = ne.collidesWith(st)) {
                            predEnemy = new DuelPredictState(predEnemy.location, ne.heading, 0.0, ne.gameTime);
                        } else {
                            predEnemy = ne;
                        }
                    } else {
                        predEnemy = predEnemy.getNextState(0, enemyTurn);
                    }

                    double tgtH = getTargetHeading(st, predEnemy, nzDir == 0 ? nonzeroSign(st.velocity) : nzDir);
                    double turn = iCollided ? 0.0 : Utils.normalRelativeAngle(tgtH - st.heading);
                    st = st.getNextState(dir, turn);
                    st = field.wallCollisionCheck(st);
                    if (iCollided = (predRammer && st.collidesWith(predEnemy))) {
                        st = new DuelPredictState(getEndLocation(), st.heading, 0.0, st.gameTime);
                    }
                    states.add(st);
                    distTrav += st.velocity;
                    travelDistances.add(distTrav);

                    if (simFutureWaves && !enemyFired && waves.size() < 2) {
                        myHist.add(0, new DuelBotState(st, gs.myState));
                        enHist.add(0, new DuelBotState(predEnemy, gs.enemyState));
                        if (gs.enemyState.gunHeat < (tick + 1) * field.gunCoolingRate) {
                            enemyFired = true;
                            DuelMoveWave fw = new DuelMoveWave(field, null, enHist, myHist,
                                    clip(Math.min(gs.enemyState.energy, gs.lastEnemyBulletPower), 0.1, 3.0),
                                    true, true, true);
                            fw.ticksUntilBreak = fw.getTicksUntilBreak(gs.myState);
                            waves.add(fw);
                        }
                    }

                    if (precise) {
                        for (DuelMoveWave w : waves) {
                            DuelFoam foam = w.getFoam(st);
                            if (w == surfWave && foam.status >= DuelWave.WILL_PASS_THIS_TICK) passed = true;
                            if (foam.status == DuelWave.BREAKING || foam.status == DuelWave.WILL_PASS_THIS_TICK) {
                                DuelRange r = visitOffsetRanges.get(w);
                                if (r == null) visitOffsetRanges.put(w, foam.hitOffsetRange);
                                else r.merge(foam.hitOffsetRange);
                            }
                        }
                    } else if (surfWave != null) {
                        passed = surfWave.source.distance(st.location) < (1 + st.gameTime - surfWave.fireTime) * surfWave.speed;
                    }
                }
                extension = new ArrayList<>(path.subList(pathStart, path.size()));
            }

            DuelMoveWave getSurfWave() {
                DuelPredictState st = states.get(states.size() - 1);
                int minT = 1000;
                DuelMoveWave best = null;
                for (DuelMoveWave w : waves) {
                    int t = w.getTicksUntilPasses(st);
                    if (t > 1 && t < minT) {
                        minT = t;
                        best = w;
                    }
                }
                return best;
            }

            Point2D.Double getEndLocation() {
                return states.get(states.size() - 1).location;
            }

            double getTargetHeading(DuelPredictState st, DuelPredictState enSt, int dir) {
                double ab = enSt.absoluteBearing(st);
                double dist = st.distance(enSt);
                double nextV = DuelPhysics.nextVelocity(st.velocity, dir);
                dir = (nextV == 0.0) ? dir : (int) Math.signum(nextV);
                int orb = DuelGeom.orbitDir(ab, st.heading, dir);

                double tgtH;
                if (strategy.antiRam) {
                    tgtH = ab + antiRamSide * Math.max(0.7, 1.5 - dist / 400.0);
                    if (dir == -1) tgtH += Math.PI;
                } else if (strategy.ram) {
                    DuelPredictState ef = enSt;
                    for (int i = 0; i < Math.min(10, (int) (dist / 20.0)); i++) {
                        ef = ef.getNextState((int) Math.signum(enSt.velocity), enemyTurn);
                    }
                    tgtH = st.absoluteBearing(ef);
                    if (dir == -1) tgtH += Math.PI;
                    return tgtH;
                } else {
                    // Adaptive safe-dominance distance: close smoothly against 0%-hit-rate opponents to cut bullet flight time 3x!
                    double prefDist = strategy.preferredDistance();
                    double attack;
                    if (prefDist < 550.0) {
                        if (dist > prefDist + 20.0) {
                            double maxAtk = (prefDist < 420.0) ? 0.62 : 0.30;
                            attack = Math.min(maxAtk, (dist - prefDist) / 320.0);
                        } else {
                            attack = -Math.max((waves.isEmpty() ? 1.5 : 1.0) * (prefDist - dist) / prefDist, 0.0);
                        }
                    } else {
                        attack = -Math.max((waves.isEmpty() ? 1.5 : 1.0) * (prefDist - dist) / prefDist, 0.0);
                    }
                    tgtH = ab + orb * (attack + dir * Math.PI * 0.5);
                }

                double turn = Utils.normalRelativeAngle(tgtH - st.heading);
                double nextH = st.heading + DuelPhysics.turnIncrement(turn, st.velocity);
                if (strategy.walkingStickSmooth) {
                    tgtH = field.walkingStickSmooth(st.location, tgtH, dir, orb, 150.0, 25.0);
                    turn = Utils.normalRelativeAngle(tgtH - st.heading);
                    nextH = st.heading + DuelPhysics.turnIncrement(turn, st.velocity);
                }
                double off = (dir == 1) ? 0.0 : Math.PI;
                return field.fancyStickSmooth(Utils.normalAbsoluteAngle(nextH + off), Math.abs(nextV),
                        st.location.x, st.location.y, orb) + off;
            }

            static DuelPredictState simulateRammer(DuelPredictState myS, DuelPredictState enS, boolean collided, DuelField field) {
                double ramH = enS.absoluteBearing(myS);
                ramH += myS.velocity * Math.sin(myS.heading - ramH) / 15.0;
                double turn = Utils.normalRelativeAngle(ramH - enS.heading);
                int dir = 1;
                if (turn < -Math.PI * 0.5) { turn += Math.PI; dir = -1; }
                else if (turn > Math.PI * 0.5) { turn -= Math.PI; dir = -1; }
                return field.wallCollisionCheck(enS.getNextState(dir, collided ? 0.0 : turn));
            }
        }

        static final class DuelPathSurfer {
            private static final double THIRD_WAVE_DISCOUNT = 0.75;

            final DuelGameState gs;
            final DuelStrategy strategy;
            final DuelDangerEstimator dangerEstimator;
            final DuelField field;
            final DuelPaths paths;
            final List<Node> currentPlan = new ArrayList<>();
            final VisitRanges visitRanges = new VisitRanges();
            final VisitRanges planVisitRanges = new VisitRanges();

            private List<DuelMoveWave> waves;
            private double[] minFutureDanger;
            private int nextNodeId = 0;

            DuelPathSurfer(DuelStrategy strategy, DuelDangerEstimator de, DuelField field, DuelPaths paths) {
                this.strategy = strategy;
                this.gs = strategy.gs;
                this.dangerEstimator = de;
                this.field = field;
                this.paths = paths;
            }

            void clearState() {
                currentPlan.clear();
                visitRanges.ranges.clear();
                planVisitRanges.ranges.clear();
            }

            void surf(AdvancedRobot bot, List<DuelMoveWave> waves) {
                this.waves = waves;
                nextNodeId = 0;

                if (!currentPlan.isEmpty()) {
                    List<Integer> ext = currentPlan.get(0).s.extension;
                    if (!ext.isEmpty()) ext.remove(0);
                    if (ext.isEmpty()) currentPlan.remove(0);
                }

                if ((waves.size() >= 2 && waves.get(1).ticksUntilBreak - waves.get(0).ticksUntilBreak <= 3)
                        || (waves.size() >= 3 && waves.get(2).ticksUntilBreak - waves.get(1).ticksUntilBreak <= 3)) {
                    minFutureDanger = new double[]{0.0, 0.0, 0.0};
                } else {
                    double d3 = visitRanges.getMinDanger(2) * THIRD_WAVE_DISCOUNT;
                    minFutureDanger = new double[]{d3 + visitRanges.getMinDanger(1), d3, 0.0};
                }

                Node root = new Node();
                Node best = root.search(Double.POSITIVE_INFINITY);
                if (best == null) best = root;
                DuelSimulation s = best.s;
                clearState();

                root.updateVisitRange(visitRanges, true);
                Node anc = best;
                while (anc.parent != null) {
                    currentPlan.add(0, anc);
                    anc = anc.parent;
                    anc.updateVisitRange(planVisitRanges, false);
                }

                if (s.states.size() >= 2 && !s.path.isEmpty()) {
                    List<DuelBotState> fut = new ArrayList<>(s.states.size() - 1);
                    for (int i = 1; i < s.states.size(); i++) {
                        fut.add(new DuelBotState(s.states.get(i), gs.myState));
                    }
                    gs.setMyFutureStates(fut);
                    bot.setTurnRightRadians(Utils.normalRelativeAngle(s.states.get(1).heading - s.states.get(0).heading));
                    int p0 = s.path.get(0);
                    bot.setAhead(p0 == 0 ? ((strategy.antiRam ? 0.0 : Math.random() - 0.5) / 1e12) : p0 * Double.POSITIVE_INFINITY);
                    if (strategy.ram) {
                        double th = s.getTargetHeading(gs.myState, gs.enemyState, p0);
                        double tr = Utils.normalRelativeAngle(th - bot.getHeadingRadians());
                        bot.setMaxVelocity(Math.max(0.0, Math.abs(tr) < Math.PI / 9.0 ? 8.0 : 8.0 - Math.abs(tr / (Math.PI / 6.0))));
                    } else {
                        bot.setMaxVelocity(8.0 - Math.random() / 1e12);
                    }
                }
            }

            static double getWaveWeight(DuelMoveWave w) {
                return (0.2 + w.power) / Math.sqrt(4.0 + Math.max(1, w.ticksUntilBreak));
            }

            final class VisitRanges {
                final Map<DuelMoveWave, DuelRange> ranges = new HashMap<>();

                void add(DuelMoveWave w, DuelRange gfr) {
                    DuelRange cur = ranges.get(w);
                    if (cur != null) cur.merge(gfr);
                    else ranges.put(w, new DuelRange(gfr));
                }

                void addAll(VisitRanges o) {
                    for (Map.Entry<DuelMoveWave, DuelRange> e : o.ranges.entrySet()) {
                        add(e.getKey(), e.getValue());
                    }
                }

                double getMinDanger(int waveIdx) {
                    if (waveIdx >= waves.size()) return 0.0;
                    DuelMoveWave w = waves.get(waveIdx);
                    DuelRange r = ranges.get(w);
                    if (r == null) return 0.0;
                    return 0.9 * getWaveWeight(w)
                            * dangerEstimator.getBestApproximateDanger(w, gs.myState.location.distance(w.source) + 100.0, r).danger;
                }
            }

            final class Node implements Comparable<Node> {
                final int id = nextNodeId++;
                final Node parent;
                final DuelMoveWave surfWave;
                final int depth;
                final DuelSimulation s;
                final TreeSet<Node> children = new TreeSet<>();
                final DuelApproxDangerLoc approxLoc;
                final VisitRanges visitRanges = new VisitRanges();
                final boolean fromCurrentPlan;

                double waveDanger;
                final double dangerMul;
                final double baseDanger;

                Node() {
                    this.parent = null;
                    this.surfWave = null;
                    this.s = new DuelSimulation(strategy, field, waves);
                    this.depth = 0;
                    this.fromCurrentPlan = true;
                    this.approxLoc = null;
                    this.baseDanger = (!strategy.antiRam && strategy.antiHOT && gs.enemyHitRate.getHitRate() < 0.025) ? 0.0008 : 0.01;
                    this.dangerMul = 1.0;
                }

                Node(Node parent, List<Integer> ext, int antiRamSide, DuelMoveWave surfWave) {
                    this.parent = parent;
                    this.surfWave = surfWave;
                    this.s = new DuelSimulation(parent.s, ext, antiRamSide);
                    this.depth = parent.depth + 1;
                    this.fromCurrentPlan = currentPlan.size() > parent.depth
                            && currentPlan.get(parent.depth).s.extension == ext;
                    this.approxLoc = null;

                    s.simulate(surfWave, true, strategy.antiRam && depth == 1 && gs.enemyState.energy > 0.0);
                    for (Map.Entry<DuelMoveWave, DuelRange> e : s.visitOffsetRanges.entrySet()) {
                        DuelMoveWave w = e.getKey();
                        DuelRange gfr = w.getGFRange(e.getValue());
                        waveDanger += getWaveWeight(w) * dangerEstimator.getDanger(w, gfr);
                        visitRanges.add(w, gfr);
                    }
                    this.baseDanger = parent.baseDanger + strategy.getAntiMirrorDanger(s.states, waveDanger - parent.waveDanger);
                    this.dangerMul = (depth == 1 || strategy.antiRam) ? computeDangerMul() : parent.dangerMul;
                }

                Node(Node parent, DuelMoveWave surfWave) {
                    this.parent = parent;
                    this.surfWave = surfWave;
                    this.s = parent.s;
                    this.depth = parent.depth + 1;
                    this.fromCurrentPlan = parent.fromCurrentPlan;
                    this.baseDanger = parent.baseDanger;
                    this.waveDanger = parent.waveDanger;
                    this.dangerMul = parent.dangerMul;

                    DuelSimulation fwd = new DuelSimulation(s, DuelPaths.FORWARD_PATH, s.antiRamSide);
                    DuelSimulation bwd = new DuelSimulation(s, DuelPaths.BACKWARD_PATH, s.antiRamSide);
                    fwd.simulate(surfWave, false, false);
                    bwd.simulate(surfWave, false, false);
                    double dist = Math.min(s.getEndLocation().distance(surfWave.source),
                            Math.min(fwd.getEndLocation().distance(surfWave.source),
                                    bwd.getEndLocation().distance(surfWave.source)));
                    DuelRange gfr = DuelRange.fromUnsorted(surfWave.getGF(fwd.getEndLocation()), surfWave.getGF(bwd.getEndLocation()));
                    this.approxLoc = dangerEstimator.getBestApproximateDanger(surfWave, dist, gfr);
                    this.waveDanger += getWaveWeight(surfWave) * approxLoc.danger * THIRD_WAVE_DISCOUNT;
                    visitRanges.add(surfWave, new DuelRange(
                            Math.max(gfr.start - approxLoc.width * 0.5, -0.99999),
                            Math.min(gfr.end + approxLoc.width * 0.5, 0.99999)));
                }

                double getDanger() {
                    return (baseDanger + waveDanger) * dangerMul;
                }

                private double computeDangerMul() {
                    Point2D.Double endLoc = s.getEndLocation();
                    Point2D.Double enLoc = gs.enemyState.location;
                    double endD = Math.max(1.0, endLoc.distance(enLoc));
                    double startD = s.states.get(0).location.distance(enLoc);
                    double mul = Math.exp(Math.min(5.0, startD / endD));
                    if (strategy.ram) return 1.0 / mul;
                    if (!gs.enemyIsAlive) return Math.pow(mul, 0.01);
                    if (strategy.antiRam) {
                        mul /= Math.sqrt(Math.max(1.0, endLoc.distance(s.predEnemy.location)));
                        mul /= Math.sqrt(18.0 + Math.max(0.0, field.wallDistance(endLoc)));
                        mul /= Math.max(0.05, DuelGeom.wallRestriction(field, enLoc, endLoc, 9.0));
                    } else {
                        double prefDist = strategy.preferredDistance();
                        if (prefDist < 400.0) {
                            double minSafeD = gs.enemyFiredThisRound ? Math.max(255.0, prefDist - 25.0) : (prefDist - 20.0);
                            if (endD < minSafeD) {
                                mul = Math.exp(Math.min(5.0, minSafeD / endD));
                            } else if (endD > prefDist + 25.0 && (!gs.enemyFiredThisRound || waveDanger < 0.005)) {
                                mul = 1.0 + 0.65 * Math.min(2.0, (endD - prefDist) / 260.0);
                            } else {
                                mul = 1.0;
                            }
                            if (gs.enemyFiredThisRound) {
                                double spd = DuelPhysics.bulletSpeed(gs.lastEnemyBulletPower);
                                mul *= Math.max(0.05, DuelGeom.wallRestriction(field, endLoc, enLoc, spd));
                                mul /= Math.max(0.01, sqr(DuelGeom.wallRestriction(field, enLoc, endLoc, spd)));
                            }
                        } else {
                            double spd = DuelPhysics.bulletSpeed(gs.lastEnemyBulletPower);
                            mul *= Math.max(0.05, DuelGeom.wallRestriction(field, endLoc, enLoc, spd));
                            mul /= Math.max(0.01, sqr(DuelGeom.wallRestriction(field, enLoc, endLoc, spd)));
                        }
                    }
                    return mul;
                }

                Node search(double bestDanger) {
                    addChildren();
                    if (children.isEmpty()) return this;
                    Node bestDesc = null;
                    for (Node child : children) {
                        if (child.getDanger() + minFutureDanger[depth] * child.dangerMul > bestDanger) {
                            break;
                        }
                        Node desc = child.search(bestDanger);
                        if (desc != null && desc.getDanger() < bestDanger) {
                            bestDesc = desc;
                            bestDanger = desc.getDanger();
                        }
                    }
                    return bestDesc;
                }

                private void addChildren() {
                    int maxDepth = (gs.cpuGuardLevel >= 2) ? 1 : ((gs.cpuGuardLevel == 1) ? 2 : 3);
                    if (depth >= maxDepth) return;
                    DuelMoveWave nextW = s.getSurfWave();
                    if (nextW == null && depth > 0) return;
                    if (depth == 2) {
                        if (!nextW.isVirtual) children.add(new Node(this, nextW));
                    } else if (strategy.antiRam) {
                        addChild(DuelPaths.HALT_PATH, 1, nextW);
                        addChild(DuelPaths.HALT_PATH, -1, nextW);
                        addChild(DuelPaths.FORWARD_PATH, 1, nextW);
                        addChild(DuelPaths.FORWARD_PATH, -1, nextW);
                        addChild(DuelPaths.BACKWARD_PATH, 1, nextW);
                        addChild(DuelPaths.BACKWARD_PATH, -1, nextW);
                    } else {
                        Node cur = (fromCurrentPlan && currentPlan.size() > depth)
                                ? addChild(currentPlan.get(depth).s.extension, 1, nextW) : null;
                        boolean pureAntiHot = (depth == 0 && !strategy.ram && !strategy.antiRam
                                && strategy.antiHOT && gs.enemyIsAlive
                                && gs.enemyHitRate.getHitRate() < 0.015
                                && (gs.enemyFiredThisRound || gs.enemyHitRate.getShots() > 0)
                                && Math.abs(gs.myState.velocity) >= 5.5);
                        if (pureAntiHot) {
                            List<Integer> contExt = (gs.myState.velocity > 0.0) ? DuelPaths.FORWARD_PATH : DuelPaths.BACKWARD_PATH;
                            Node contNode = addChild(contExt, 1, nextW);
                            if (contNode != null) {
                                Point2D.Double endLoc = contNode.s.getEndLocation();
                                double wd = field.wallDistance(endLoc);
                                double ed = endLoc.distance(gs.enemyState.location);
                                // Keep gliding at full 8 px/tick unless approaching a wall, crowding enemy, or real wave danger!
                                if (wd >= 44.0 && ed >= 265.0 && contNode.waveDanger < 0.045) {
                                    return;
                                }
                            }
                        }
                        Node fwd = addChild(DuelPaths.FORWARD_PATH, 1, nextW);
                        if (fwd == null) fwd = cur;
                        Node bwd = addChild(DuelPaths.BACKWARD_PATH, 1, nextW);
                        if (bwd == null) bwd = cur;
                        if (!pureAntiHot) {
                            addChild(DuelPaths.HALT_PATH, 1, nextW);
                            if (nextW != null) {
                                boolean dualPocket = (depth == 0 && waves.size() >= 2 && gs.enemyHitRate.getHitRate() >= 0.03);
                                if (fwd != null) {
                                    Point2D.Double[] p1 = new Point2D.Double[1];
                                    addChild(fwd.getCandidateExtension(nextW, 0.0, null, p1), 1, nextW);
                                    addChild(fwd.getCandidateExtension(nextW, 8.0, null, null), 1, nextW);
                                    if (dualPocket && p1[0] != null) {
                                        addChild(fwd.getCandidateExtension(nextW, 0.0, p1[0], null), 1, nextW);
                                    }
                                }
                                if (bwd != null) {
                                    Point2D.Double[] p1 = new Point2D.Double[1];
                                    addChild(bwd.getCandidateExtension(nextW, 0.0, null, p1), 1, nextW);
                                    addChild(bwd.getCandidateExtension(nextW, -8.0, null, null), 1, nextW);
                                    if (dualPocket && p1[0] != null) {
                                        addChild(bwd.getCandidateExtension(nextW, 0.0, p1[0], null), 1, nextW);
                                    }
                                }
                            }
                        }
                    }
                }

                private Node addChild(List<Integer> ext, int side, DuelMoveWave w) {
                    if (ext == null || ext.isEmpty() || extInChildren(ext, side)) return null;
                    Node child = new Node(this, ext, side, w);
                    if (!extInChildren(child.s.extension, side)) {
                        children.add(child);
                        return child;
                    }
                    return null;
                }

                private boolean extInChildren(List<Integer> ext, int side) {
                    for (Node c : children) {
                        if (extMatch(c, ext, side)) return true;
                    }
                    return false;
                }

                private boolean extMatch(Node c, List<Integer> ext, int side) {
                    if (c.s.antiRamSide != side) return false;
                    int pd = 0, cd = 0;
                    int len = Math.max(ext.size(), c.s.extension.size());
                    for (int i = 0; i < len; i++) {
                        if (i < ext.size()) pd = ext.get(i);
                        if (i < c.s.extension.size()) cd = c.s.extension.get(i);
                        if (pd != cd) return false;
                    }
                    return true;
                }

                private List<Integer> getCandidateExtension(DuelMoveWave w, double targetVel,
                                                            Point2D.Double avoidPt, Point2D.Double[] outBestPt) {
                    if (s.states.size() <= 2) return null;
                    Point2D.Double bestPt = null;
                    double bestD = Double.MAX_VALUE;
                    double bestDist = 0.0;
                    for (int i = s.startTick; i < s.states.size(); i++) {
                        Point2D.Double loc = s.states.get(i).location;
                        if (avoidPt != null && loc.distance(avoidPt) < 42.0) continue;
                        double d = dangerEstimator.getApproximateDanger(w, loc);
                        if (d < bestD) {
                            bestD = d;
                            bestDist = (i == s.startTick) ? 0.0 : s.travelDistances.get(i);
                            bestPt = loc;
                        }
                    }
                    if (bestPt == null) return null;
                    if (outBestPt != null) outBestPt[0] = bestPt;
                    return paths.getMatchingPath(s.states.get(0).velocity,
                            Math.max(1, w.getTicksUntilPasses(bestPt, gs.gameTime) - 1 - s.startTick),
                            bestDist, targetVel);
                }

                void updateVisitRange(VisitRanges dst, boolean full) {
                    for (Node c : children) {
                        dst.addAll(c.visitRanges);
                        if (full) c.updateVisitRange(dst, true);
                    }
                }

                @Override
                public int compareTo(Node o) {
                    double a = getDanger() - (fromCurrentPlan ? 100.0 : 0.0);
                    double b = o.getDanger() - (o.fromCurrentPlan ? 100.0 : 0.0);
                    int cmp = Double.compare(a, b);
                    return (cmp != 0) ? cmp : Integer.compare(this.id, o.id);
                }
            }
        }

        // ---------------------------------------------------------------------
        // ACTIVE BULLET SHADOW SCORER
        // ---------------------------------------------------------------------
        static final class DuelShadowScorer {
            final DuelPathSurfer surfer;

            DuelShadowScorer(DuelPathSurfer surfer) {
                this.surfer = surfer;
            }

            List<Double> getHelpfulShadowGFs(DuelWave w) {
                List<Double> gfs = new ArrayList<>();
                for (DuelPathSurfer.Node n : surfer.currentPlan) {
                    if (n.surfWave == null) continue;
                    // 1) Exact center of our 36x36 body's angular intersection with this wave (highest-value shadow!)
                    DuelRange vr = n.s.visitOffsetRanges.get(n.surfWave);
                    if (vr != null && !vr.isEmpty()) {
                        w.trackPreciseShadows = true;
                        w.shadow = null;
                        w.addBulletShadows(new DuelBullet(n.surfWave, n.surfWave.absoluteBearing + vr.middle()));
                        if (w.shadow != null) {
                            double gf = w.getGF(w.shadow.middle());
                            if (Math.abs(gf) < 0.99) gfs.add(gf);
                        }
                        w.trackPreciseShadows = false;
                    }
                    // 2) End-of-wave position shadow
                    w.trackPreciseShadows = true;
                    w.shadow = null;
                    w.addBulletShadows(new DuelBullet(n.surfWave, DuelGeom.absBearing(n.surfWave.source, n.s.getEndLocation())));
                    if (w.shadow != null) {
                        double gf = w.getGF(w.shadow.middle());
                        if (Math.abs(gf) < 0.99) gfs.add(gf);
                    }
                    w.trackPreciseShadows = false;
                    // 3) Highest-danger bin inside our reachable planned window (surgical high-value bullet block!)
                    DuelRange reach = surfer.planVisitRanges.ranges.get(n.surfWave);
                    if (reach != null && !reach.isEmpty()) {
                        DuelGFBins bins = DuelWave.BINS;
                        double[] ud = surfer.dangerEstimator.getDangersWithoutShadows(n.surfWave);
                        int b0 = bins.getBin(reach.start), b1 = bins.getBin(reach.end);
                        int peakB = -1;
                        double peakD = -1.0;
                        for (int b = b0; b <= b1; b++) {
                            if (ud[b] > peakD) { peakD = ud[b]; peakB = b; }
                        }
                        if (peakB >= 0 && peakD > 0.0) {
                            w.trackPreciseShadows = true;
                            w.shadow = null;
                            w.addBulletShadows(new DuelBullet(n.surfWave, n.surfWave.getBearing(bins.midPoint[peakB])));
                            if (w.shadow != null) {
                                double gf = w.getGF(w.shadow.middle());
                                if (Math.abs(gf) < 0.99) gfs.add(gf);
                            }
                            w.trackPreciseShadows = false;
                            // 4) Second distinct danger peak inside reachable window (>= 6 bins away)
                            int peakB2 = -1;
                            double peakD2 = -1.0;
                            for (int b = b0; b <= b1; b++) {
                                if (Math.abs(b - peakB) >= 6 && ud[b] > peakD2) { peakD2 = ud[b]; peakB2 = b; }
                            }
                            if (peakB2 >= 0 && peakD2 > 0.0) {
                                w.trackPreciseShadows = true;
                                w.shadow = null;
                                w.addBulletShadows(new DuelBullet(n.surfWave, n.surfWave.getBearing(bins.midPoint[peakB2])));
                                if (w.shadow != null) {
                                    double gf = w.getGF(w.shadow.middle());
                                    if (Math.abs(gf) < 0.99) gfs.add(gf);
                                }
                                w.trackPreciseShadows = false;
                            }
                        }
                    }
                }
                return gfs;
            }

            List<Double> getDangersAfterNewShadows(List<Double> gfs, DuelWave w) {
                List<WaveDangers> wds = new ArrayList<>();
                for (DuelPathSurfer.Node n : surfer.currentPlan) {
                    if (n.surfWave != null && surfer.planVisitRanges.ranges.containsKey(n.surfWave)) {
                        wds.add(new WaveDangers(n));
                    }
                }
                List<Double> out = new ArrayList<>(gfs.size());
                int cnt = wds.size();
                for (double gf : gfs) {
                    DuelBullet b = new DuelBullet(w, w.getBearing(gf));
                    double sum = 0.0;
                    for (WaveDangers wd : wds) sum += wd.getMinDanger(b);
                    out.add(Math.pow(1e-6 + sum, cnt));
                }
                return out;
            }

            final class WaveDangers {
                final DuelMoveWave w;
                final double baseDanger;
                final double[] unshadowed;
                final int rStart, rEnd, vStart, vEnd, widthBins, depth;

                WaveDangers(DuelPathSurfer.Node n) {
                    DuelGFBins bins = DuelWave.BINS;
                    this.w = n.surfWave;
                    this.depth = n.depth;
                    double width = DuelGeom.maxBotAngle(n.s.getEndLocation().distance(w.source))
                            / Math.max(0.05, 0.5 * (w.maePrecise[0] + w.maePrecise[1]));
                    this.widthBins = Math.max(1, (int) Math.ceil(width / bins.binWidth));
                    this.unshadowed = surfer.dangerEstimator.getDangersWithoutShadows(w);
                    DuelRange reach = surfer.planVisitRanges.ranges.get(w);
                    this.rStart = bins.getBin(reach.start);
                    this.rEnd = bins.getBin(reach.end);
                    if (n.approxLoc == null) {
                        DuelRange vr = n.s.visitOffsetRanges.get(w);
                        if (vr == null) {
                            this.vStart = -1;
                            this.vEnd = -1;
                        } else {
                            DuelRange pr = w.getGFRange(vr);
                            this.vStart = bins.getBin(pr.start);
                            this.vEnd = bins.getBin(pr.end);
                        }
                    } else {
                        this.vStart = bins.getBin(n.approxLoc.startGF);
                        this.vEnd = bins.getBin(n.approxLoc.endGF);
                    }
                    this.baseDanger = getMinDanger(w.shadows);
                }

                double getMinDanger(DuelBullet b) {
                    double[] sh = w.shadows.clone();
                    if (w.addBulletShadows(b, sh)) return getMinDanger(sh);
                    return baseDanger;
                }

                double getMinDanger(double[] sh) {
                    double visitD = 0.0;
                    double minD = (rEnd < rStart + widthBins) ? 0.0 : Double.POSITIVE_INFINITY;
                    double curD = 0.0;
                    for (int i = rStart; i <= rEnd; i++) {
                        double bd = unshadowed[i] * (1.0 - sh[i]);
                        curD += bd;
                        if (i >= vStart && i <= vEnd) visitD += bd;
                        if (i >= rStart + widthBins) {
                            if (curD < minD) minD = curD;
                            curD -= unshadowed[i - widthBins] * (1.0 - sh[i - widthBins]);
                        }
                    }
                    double vw = (depth == 3) ? 0.0 : (1.0 / depth);
                    return w.power * (vw * visitD + (1.0 - vw) * minD);
                }
            }
        }

        // ---------------------------------------------------------------------
        // ANALYTICAL LAGRANGE-MULTIPLIER BULLET POWER SELECTOR
        // ---------------------------------------------------------------------
        static final class DuelBulletPowerSelector {
            private static final double[] CANDIDATE_POWERS = {
                    2.99, 2.75, 2.49, 2.3, 2.2, 2.1, 1.99, 1.9, 1.8, 1.7, 1.6, 1.49, 1.4, 1.3, 1.2, 1.1, 0.99,
                    0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.49, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2,
                    0.175, 0.15, 0.125, 0.1
            };
            private static final double FULL_POWER_DIST = 155.0;
            private static final double MIN_ENERGY = 0.05;
            private static final double BULLET_DMG_BONUS = 0.2;

            final DuelGameState gs;
            final DuelField field;
            final double pointsForWin;
            final double myE, enE;
            final BP enemyBP;

            DuelBulletPowerSelector(DuelGameState gs, DuelField field, boolean isMeleeEndgame) {
                this.gs = gs;
                this.field = field;
                this.pointsForWin = isMeleeEndgame ? 155.0 : 60.0;
                this.myE = gs.myState.energy;
                this.enE = gs.enemyState.energy;
                double ep = Math.min(enE, gs.lastEnemyBulletPower < 0.0 ? gs.enemyFirstShotBulletPower : gs.lastEnemyBulletPower);
                this.enemyBP = new BP(Math.max(0.1, ep), false);
            }

            static double[] bestBulletPowerAndWinProb(DuelGameState gs, DuelStrategy strategy, DuelField field, boolean isMeleeEndgame) {
                DuelBulletPowerSelector sel = new DuelBulletPowerSelector(gs, field, isMeleeEndgame);
                boolean fullPower = gs.myState.distance(gs.enemyState) < FULL_POWER_DIST || strategy.antiRamCount > 0;
                double myE = gs.myState.energy;
                double enE = gs.enemyState.energy;

                double killE = enE + (strategy.tryToDisable ? -0.011 : 0.0);
                double minKillP = (killE > 4.0) ? ((killE + 2.0) / 6.0) : (killE / 4.0);

                double bestP = 1.9;
                if (fullPower) {
                    bestP = Math.nextAfter(2.95, -1.0);
                } else {
                    double bestScore = Double.NEGATIVE_INFINITY;
                    boolean ratio = gs.roundNum <= 4;
                    for (double p : CANDIDATE_POWERS) {
                        double sc = sel.scorePower(p, ratio);
                        if (sc > bestScore) {
                            bestScore = sc;
                            bestP = p;
                        }
                    }
                }

                bestP = clip(bestP, 0.1, Math.max(0.1, minKillP));
                bestP = Math.min(bestP, myE - MIN_ENERGY);
                if (fullPower) {
                    bestP = Math.max(bestP, 0.1);
                } else if (myE < 5.0 && myE > enE) {
                    bestP = Math.min(myE - enE - 0.11, bestP);
                }
                double wp = (bestP >= 0.1) ? sel.estimateWinProb(bestP) : 0.5;
                return new double[]{bestP, wp};
            }

            private double scorePower(double power, boolean ratio) {
                BP myBP = new BP(power, true);
                double ticksLeft = estTicksLeft(myBP, myBP.hr, enemyBP.hr);
                double myDmg = gs.myHitRate.getDamageThisRound() + myBP.dmg * myBP.hr * ticksLeft;
                double enDmg = gs.enemyHitRate.getDamageThisRound() + enemyBP.dmg * enemyBP.hr * ticksLeft;
                double wp = estimateWinProb(power);
                // Only boost damage weight when firing is energy-positive (myBP.hr >= 0.14); in energy-negative surfer duels conserve energy!
                double dmgWeight = (!ratio && wp > 0.78 && myE > enE + 15.0 && myBP.hr >= 0.14) ? 1.35 : 1.0;
                double mySc = myDmg * dmgWeight * (1.0 + BULLET_DMG_BONUS * wp) + pointsForWin * wp;
                double enSc = enDmg * (1.0 + BULLET_DMG_BONUS * (1.0 - wp)) + pointsForWin * (1.0 - wp);
                if (ratio) {
                    double myTot = gs.myHitRate.getApproxScore() + mySc;
                    return myTot / Math.max(1e-6, myTot + gs.enemyHitRate.getApproxScore() + enSc);
                }
                return mySc - enSc;
            }

            double estimateWinProb(double power) {
                BP myBP = new BP(power, true);
                double a = myE * myBP.dmg + enE * myBP.gain;
                double b = enE * enemyBP.dmg + myE * enemyBP.gain;
                double denom = a * a + b * b;
                if (denom < 1e-12) return 0.5;
                double lam = ((enE * myBP.loss) - (myE * enemyBP.loss) - (myBP.hr * a) + (enemyBP.hr * b)) / denom;
                double myNeed = lam * a + myBP.hr;
                double enNeed = -lam * b + enemyBP.hr;
                if (myNeed <= 0.0 || enNeed >= 1.0) return 1.0;
                if (myNeed >= 1.0 || enNeed <= 0.0) return 0.0;
                double ticksLeft = estTicksLeft(myBP, myNeed, enNeed);
                return Math.sqrt(Math.max(0.0, (1.0 - myBP.probAboveHR(myNeed, ticksLeft)) * enemyBP.probAboveHR(enNeed, ticksLeft)));
            }

            private double estTicksLeft(BP myBP, double myHR, double enHR) {
                double myLoss = Math.max(enemyBP.dmg * enHR - myBP.gain * myHR + myBP.loss, 1e-4);
                double enLoss = Math.max(myBP.dmg * myHR - enemyBP.gain * enHR + enemyBP.loss, 1e-4);
                return Math.min(myE / myLoss, enE / enLoss);
            }

            private final class BP {
                final int cooldown;
                final double dmg, gain, loss, hr;

                BP(double power, boolean isMine) {
                    this.cooldown = Math.max(1, (int) (DuelPhysics.gunHeat(power) / Math.max(0.01, field.gunCoolingRate)));
                    this.dmg = DuelPhysics.bulletDamage(power) / cooldown;
                    this.gain = 3.0 * power / cooldown;
                    this.loss = power / cooldown;
                    double ehr = Math.min(0.15, gs.enemyHitRate.estimateHitRate(power));
                    this.hr = isMine ? Math.max(ehr, gs.myHitRate.estimateHitRate(power)) : ehr;
                }

                double probAboveHR(double targetHR, double ticks) {
                    double shots = ticks / cooldown;
                    double expH = hr * shots;
                    double tgtH = targetHR * shots;
                    double var = Math.max(1e-9, hr * (1.0 - hr) * shots);
                    return phi((tgtH - expH) / Math.sqrt(var));
                }
            }

            private static double erf(double z) {
                double t = 1.0 / (1.0 + 0.5 * Math.abs(z));
                double ans = 1.0 - t * Math.exp(-z * z - 1.26551223
                        + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806
                        + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
                return z >= 0.0 ? ans : -ans;
            }

            private static double phi(double x) {
                return 0.5 * (1.0 + erf(x / Math.sqrt(2.0)));
            }
        }

        // ---------------------------------------------------------------------
        // NEURO-SYMBOLIC POWER-LAW KD-TREE SWEEP-LINE AIM MODEL + RESIDUAL MLP
        // ---------------------------------------------------------------------
        static final class DuelTimedRange {
            final DuelRange range;
            final int seq;
            DuelTimedRange(DuelRange range, int seq) {
                this.range = range;
                this.seq = seq;
            }
        }

        static final class DuelKnnAimModel {
            final String name;
            final DuelWaveKNN<DuelTimedRange> knn;
            final ResidualMLP mlp;
            final double recencyHalfLife;
            final double maxVirtToTrain;
            final boolean skipCollisions;
            int sampleSeq = 0;
            VisitEdge[] edges;
            double lastMaxProb = 0.2;

            DuelKnnAimModel(String name, DuelWaveKNN<DuelTimedRange> knn, ResidualMLP mlp) {
                this(name, knn, mlp, 0.0, 1e9, false);
            }

            DuelKnnAimModel(String name, DuelWaveKNN<DuelTimedRange> knn, ResidualMLP mlp,
                            double recencyHalfLife, double maxVirtToTrain, boolean skipCollisions) {
                this.name = name;
                this.knn = knn;
                this.mlp = mlp;
                this.recencyHalfLife = recencyHalfLife;
                this.maxVirtToTrain = maxVirtToTrain;
                this.skipCollisions = skipCollisions;
            }

            boolean hasData() {
                return knn.hasData();
            }

            void train(DuelWaveWithFeatures w, boolean trainNN) {
                if (skipCollisions && w.didCollide) return;
                if (maxVirtToTrain < 100.0 && !w.hasBullet && w.virtuality > maxVirtToTrain) return;
                DuelRange gfr = w.hitGFRange();
                knn.addPoint(w, new DuelTimedRange(gfr, ++sampleSeq));
                if (trainNN && mlp != null) {
                    double mid = gfr.middle();
                    double hw = Math.max(0.03, 0.5 * (gfr.end - gfr.start));
                    double wt = w.hasBullet ? 2.2 : 0.45;
                    int steps = w.hasBullet ? 7 : 2;
                    mlp.trainSample(w.nnFeats, mid, hw, wt, steps);
                }
            }

            double getAimGFFast(DuelWaveWithFeatures w) {
                return getAimGF(w, Math.max(5, knn.getNumNeighbors() / 2));
            }

            double prepareEdges(DuelWaveWithFeatures w) {
                return getAimGF(w, knn.getNumNeighbors());
            }

            private double getAimGF(DuelWaveWithFeatures w, int k) {
                List<KdEntry<DuelTimedRange>> nbrs = knn.getNeighbors(w, k);
                if (nbrs.isEmpty()) {
                    edges = null;
                    // Cold-start Circular/Linear lead fallback (critical for Melee 1v1 endgame Shot #1!)
                    double turnRate = Utils.normalRelativeAngle(w.enemyState.heading - w.prevEnemyState.heading);
                    DuelPredictState ps = w.enemyState.asPredictState();
                    int ticks = 0;
                    while (++ticks * w.speed < ps.distance(w.myState) && ticks < 85) {
                        ps = ps.getNextState(turnRate);
                    }
                    return w.getGF(w.myState.absoluteBearing(ps) - w.absoluteBearing);
                }
                double[] ws = knn.getWeights(nbrs);

                // Exponential recency weighting so Anti-Surfer experts track instantaneous surfer adaptation!
                if (recencyHalfLife > 0.0) {
                    double invHL = -0.6931471805599453 / recencyHalfLife;
                    for (int i = 0; i < nbrs.size(); i++) {
                        int age = Math.max(0, sampleSeq - nbrs.get(i).value.seq);
                        ws[i] *= Math.exp(age * invHL);
                    }
                }

                // Entropy-Calibrated Neural-Retrieval Cross-Attention: scale SwiGLU-RMSNorm modulation by live confidence!
                if (mlp != null && mlp.trainSteps >= 12) {
                    double[] nnP = mlp.predict(w.nnFeats);
                    double alpha = 0.08 + 0.20 * mlp.lastConfidence;
                    double maxP = 1e-6;
                    for (double v : nnP) if (v > maxP) maxP = v;
                    for (int i = 0; i < nbrs.size(); i++) {
                        double mid = nbrs.get(i).value.range.middle();
                        double nnNorm = nnP[gfToBin(mid)] / maxP;
                        ws[i] *= ((1.0 - alpha) + 2.0 * alpha * nnNorm);
                    }
                }

                double totW = 0.0;
                edges = new VisitEdge[2 * nbrs.size()];
                for (int i = 0; i < nbrs.size(); i++) {
                    DuelRange r = nbrs.get(i).value.range;
                    double mid = r.middle();
                    edges[2 * i] = new VisitEdge(r.start, mid, ws[i]);
                    edges[2 * i + 1] = new VisitEdge(r.end, mid, -ws[i]);
                    totW += ws[i];
                }
                Arrays.sort(edges);
                double height = 0.0;
                double maxP = 1e-6;
                for (int i = 0; i < edges.length; i++) {
                    height += edges[i].weight;
                    edges[i].prob = (totW > 1e-12) ? (height / totW) : 0.0;
                    if (edges[i].prob > maxP) maxP = edges[i].prob;
                }
                lastMaxProb = maxP;
                // Plateau-centered peak selection: favors broad high-density modes over razor-thin sliver edges!
                double bestScore = -1.0;
                int bestIdx = 0;
                for (int i = 0; i < edges.length - 1; i++) {
                    double pCur = edges[i].prob;
                    double pPrev = (i > 0) ? edges[i - 1].prob : 0.0;
                    double pNext = (i + 1 < edges.length - 1) ? edges[i + 1].prob : 0.0;
                    double sc = 0.88 * pCur + 0.06 * pPrev + 0.06 * pNext;
                    if (sc > bestScore) {
                        bestScore = sc;
                        bestIdx = i;
                    }
                }
                return 0.5 * (edges[bestIdx].gf + edges[bestIdx + 1].gf);
            }

            List<Double> getAimGFs(DuelWaveWithFeatures w, int numAngles) {
                double bestGF = getAimGF(w, knn.getNumNeighbors());
                if (edges == null || numAngles <= 1) {
                    List<Double> single = new ArrayList<>(1);
                    single.add(bestGF);
                    return single;
                }
                // Min-heap so poll() evicts the LOWEST sampleScore, retaining the TRUE top-(numAngles-1) highest-weight modes!
                PriorityQueue<VisitEdge> pq = new PriorityQueue<>(numAngles,
                        (a, b) -> Double.compare(a.sampleScore, b.sampleScore));
                for (int i = 0; i < edges.length; i++) {
                    if (edges[i].weight <= 0.0) continue;
                    double u = Math.max(1e-9, Math.random());
                    edges[i].sampleScore = Math.log(edges[i].weight) - Math.log(-Math.log(u));
                    pq.add(edges[i]);
                    if (pq.size() > numAngles - 1) pq.poll();
                }
                List<Double> out = new ArrayList<>(pq.size() + 3);
                out.add(bestGF);
                // Deterministically add up to 2 distinct secondary Sweep-Line modes (>= 0.12 GF apart) for crisp active shadowing!
                for (int mode = 0; mode < 2 && edges.length > 2; mode++) {
                    double secBestP = -1.0;
                    double secBestGF = Double.NaN;
                    for (int i = 0; i < edges.length - 1; i++) {
                        double midGF = 0.5 * (edges[i].gf + edges[i + 1].gf);
                        boolean tooClose = false;
                        for (double ex : out) {
                            if (Math.abs(midGF - ex) < 0.12) { tooClose = true; break; }
                        }
                        if (!tooClose && edges[i].prob > secBestP) {
                            secBestP = edges[i].prob;
                            secBestGF = midGF;
                        }
                    }
                    if (!Double.isNaN(secBestGF) && secBestP > 0.02) {
                        out.add(secBestGF);
                    }
                }
                for (VisitEdge e : pq) out.add(e.middle);
                return out;
            }

            double scoreAimGFNorm(double gf) {
                return scoreAimGF(gf) / Math.max(0.02, lastMaxProb);
            }

            double scoreAimGF(double gf) {
                if (edges == null || edges.length == 0) return 0.5;
                int idx = Arrays.binarySearch(edges, new VisitEdge(gf, 0.0, 0.0));
                if (idx >= 0) return edges[idx].prob;
                idx = -idx - 1;
                if (idx == 0) return 0.0;
                return edges[Math.min(idx - 1, edges.length - 1)].prob;
            }

            static final class VisitEdge implements Comparable<VisitEdge> {
                final double gf, middle, weight;
                double prob, sampleScore;
                VisitEdge(double gf, double middle, double weight) {
                    this.gf = gf; this.middle = middle; this.weight = weight;
                }
                @Override
                public int compareTo(VisitEdge o) {
                    return Double.compare(this.gf, o.gf);
                }
            }
        }

        // ---------------------------------------------------------------------
        // DUEL AIMER, MOVER & SCANNER
        // ---------------------------------------------------------------------
        static final class DuelAimer {
            private static final int ANGLES_TO_SCORE = 15;

            final DuelGameState gs;
            final DuelStrategy strategy;
            final DuelAimWaves aimWaves;
            final DuelWaveManager wm;
            final DuelField field;
            final DuelMover mover;
            final DuelShadowScorer shadowScorer;
            final ResidualMLP mainNN;
            final ResidualMLP antiSurfNN;
            final DuelKnnAimModel mainModel;
            final DuelKnnAimModel antiSurferModel;
            final DuelKnnAimModel antiSurfDeepModel;
            final DuelKnnAimModel euclidAntiModel;
            final DuelKnnAimModel[] experts;

            DuelKnnAimModel firingModel;
            MeleePifGun meleeFallbackPif;
            boolean hasFired;
            boolean isShadowing;
            boolean midRoundEntry;
            double bulletPower;
            double lastBulletPower = 1.9;
            double lastWinProb = 0.5;
            double lastAimBearing = 0.0;

            // Online Hedge / Mixture-of-Experts (MoE) Bandit + Exact Wall-Circular & 64-Tick Phase-Locked PIF Experts!
            static final class DuelPifMatcher {
                private static final int CAP = 4096;
                private static final int MAX_LEN = 64;
                private static final int TOP_K = 3;

                private final double[] vel = new double[CAP];
                private final double[] dHead = new double[CAP];
                private final double[] fwdWall = new double[CAP];
                private final double[] minWall = new double[CAP];
                private final boolean[] cont = new boolean[CAP];
                int count = 0;
                int head = 0;

                void record(double v, double dh, double fwdW, double minW, boolean continuous) {
                    vel[head] = v;
                    dHead[head] = dh;
                    fwdWall[head] = fwdW;
                    minWall[head] = minW;
                    cont[head] = continuous;
                    head = (head + 1) % CAP;
                    if (count < CAP) count++;
                }

                /** Returns [aimBearingRad, confidence(0..1)] or null if insufficient history. */
                double[] predictBearing(DuelWaveWithFeatures w, DuelField field, int preLeadTicks, int headOffset) {
                    if (count < 32 + headOffset) return null;
                    int targetHead = (head - 1 - headOffset + CAP * 2) % CAP;
                    int tailLen = 0;
                    for (int l = 0; l < MAX_LEN && l < count - headOffset - 16; l++) {
                        int idx = (targetHead - l + CAP * 2) % CAP;
                        tailLen++;
                        if (!cont[idx]) break;
                    }
                    if (tailLen < 5) return null;

                    int maxSearch = Math.min(count - headOffset - tailLen, 2800);
                    if (maxSearch <= 14) return null;

                    double[] bestErr = new double[TOP_K];
                    int[] bestPos = new int[TOP_K];
                    Arrays.fill(bestErr, Double.POSITIVE_INFINITY);
                    Arrays.fill(bestPos, -1);

                    for (int back = 12; back < maxSearch; back++) {
                        int candEnd = (targetHead - back + CAP * 2) % CAP;
                        double err = 0.0;
                        double wSum = 0.0;
                        boolean ok = true;
                        for (int l = 0; l < tailLen; l++) {
                            int cIdx = (candEnd - l + CAP * 2) % CAP;
                            int tIdx = (targetHead - l + CAP * 2) % CAP;
                            if (l > 0 && !cont[(cIdx + 1) % CAP]) {
                                ok = false;
                                break;
                            }
                            double dv = (vel[cIdx] - vel[tIdx]) / 8.0;
                            double dh = (dHead[cIdx] - dHead[tIdx]) / 0.175;
                            double dfw = (fwdWall[cIdx] - fwdWall[tIdx]);
                            double dmw = (minWall[cIdx] - minWall[tIdx]);
                            double lw = (l < 12) ? (2.6 - l * 0.12) : 1.0;
                            err += lw * (dv * dv * 2.0 + dh * dh * 2.6 + dfw * dfw * 0.45 + dmw * dmw * 0.16);
                            wSum += lw;
                            if (l == 5 && err / wSum > Math.min(0.40, bestErr[TOP_K - 1] * 2.5 + 0.03)) {
                                ok = false;
                                break;
                            }
                            if (l > 10 && err / wSum > bestErr[TOP_K - 1] * 1.45 + 0.005) {
                                ok = false;
                                break;
                            }
                        }
                        if (!ok) continue;
                        double normErr = err / Math.max(1.0, wSum);
                        if (normErr >= bestErr[TOP_K - 1]) continue;
                        int ins = TOP_K - 1;
                        while (ins > 0 && normErr < bestErr[ins - 1]) {
                            bestErr[ins] = bestErr[ins - 1];
                            bestPos[ins] = bestPos[ins - 1];
                            ins--;
                        }
                        bestErr[ins] = normErr;
                        bestPos[ins] = candEnd;
                    }

                    if (bestPos[0] < 0) return null;
                    DuelBotState es = w.enemyState;
                    double minX = 18.0, maxX = field.width - 18.0;
                    double minY = 18.0, maxY = field.height - 18.0;
                    double[] angs = new double[TOP_K];
                    double[] wts = new double[TOP_K];
                    int valid = 0;
                    double sinS = 0.0, cosS = 0.0, wTot = 0.0;

                    for (int k = 0; k < TOP_K; k++) {
                        if (bestPos[k] < 0) break;
                        double sx = es.location.x;
                        double sy = es.location.y;
                        double sh = es.heading;
                        int cursor = bestPos[k];
                        boolean broken = false;

                        for (int p = 0; p < preLeadTicks; p++) {
                            cursor = (cursor + 1) % CAP;
                            if (cursor == head || !cont[cursor]) { broken = true; break; }
                            sh = Utils.normalAbsoluteAngle(sh + dHead[cursor]);
                            double sv = vel[cursor];
                            sx = clip(sx + Math.sin(sh) * sv, minX, maxX);
                            sy = clip(sy + Math.cos(sh) * sv, minY, maxY);
                        }
                        if (broken) continue;

                        boolean hit = false;
                        for (int t = 1; t <= 90; t++) {
                            cursor = (cursor + 1) % CAP;
                            if (cursor == head || !cont[cursor]) break;
                            sh = Utils.normalAbsoluteAngle(sh + dHead[cursor]);
                            double sv = vel[cursor];
                            sx = clip(sx + Math.sin(sh) * sv, minX, maxX);
                            sy = clip(sy + Math.cos(sh) * sv, minY, maxY);
                            if (Point2D.distance(w.source.x, w.source.y, sx, sy) <= (t - 0.5) * w.speed) {
                                hit = true;
                                break;
                            }
                        }
                        if (!hit) continue;
                        double ang = DuelGeom.absBearing(w.source, new Point2D.Double(sx, sy));
                        double wt = Math.exp(-bestErr[k] / 0.008);
                        angs[valid] = ang;
                        wts[valid] = wt;
                        sinS += wt * Math.sin(ang);
                        cosS += wt * Math.cos(ang);
                        wTot += wt;
                        valid++;
                    }
                    if (valid == 0 || wTot < 1e-12) return null;
                    double meanAng = Utils.normalAbsoluteAngle(Math.atan2(sinS, cosS));
                    double spread = 0.0;
                    for (int i = 0; i < valid; i++) {
                        spread += wts[i] * Math.abs(Utils.normalRelativeAngle(angs[i] - meanAng));
                    }
                    spread /= wTot;
                    double conf = Math.exp(-bestErr[0] / 0.04) * Math.exp(-spread / 0.045);
                    return new double[]{meanAng, clip(conf, 0.0, 1.0)};
                }
            }

            final DuelPifMatcher duelPif = new DuelPifMatcher();
            final double[] moeEma = new double[]{0.15, 0.15, 0.15, 0.15};
            final double[] moeWeights = new double[]{0.25, 0.25, 0.25, 0.25};
            final double[] expertHitEma = new double[]{0.15, 0.15, 0.15, 0.15};
            final double[] lastExpertPredGF = new double[]{Double.NaN, Double.NaN, Double.NaN, Double.NaN};
            int moeRealObs = 0;
            double lastEnemyRealHitGF = 0.0;
            long lastEnemyRealHitTime = -999L;
            long lastEnemyFireTick = -999L;
            long lastAnyDamageTick = 0L;
            double prevMyEnergyForDmg = 100.0;
            double prevEnEnergyForDmg = 100.0;
            double aimProbEma = 0.12;
            double lastBestAimProb = 0.12;
            double lastShadowRatio = 1.0;
            double circHitEma = 0.15;
            double cleanCircHitEma = 0.65;
            double pifHitEma = 0.15;
            int expertObs = 0;
            String lastChosenExpert = "Main+NN";
            double lastCircPredGF = Double.NaN;
            double lastPifPredGF = Double.NaN;
            boolean lastCircWillHitWall = false;
            double lastCircFlightTicks = 20.0;
            double lastPifConf = 0.0;
            long lastPifRecordTime = -1L;
            int stationaryStreak = 0;
            int prevStationaryStreak = 0;
            long lastMyHitTime = -999L;
            boolean reactiveDodgeActive = false;
            double prevEnVel = 0.0;
            double prevEnDH = 0.0;
            int steadyMotionTicks = 0;
            double avgSegmentTicks = 0.0;
            double minSegmentTicks = 60.0;
            int segCount = 0;
            final DuelKnnAimModel stealthModel;
            final DuelKnnAimModel stealthFastModel;
            boolean stealthGunReset = false;
            int stealthTrainedWaves = 0;
            double stealthModelHitEma = 0.45;
            double stealthFastHitEma = 0.50;
            // Enemy bullet-shielding detection & countermeasure state (100% general, zero opponent names)
            boolean enemyShielding = false;
            boolean enemyShieldSuspected = false;
            int roundRealFired = 0;
            int roundShieldCollides = 0;
            int consecShieldCollides = 0;
            int consecCleanReal = 0;
            double shieldCollideEma = 0.0;
            long lastShieldCollideTime = -999L;
            double shieldAimNoiseRad = 0.0;

            DuelAimer(DuelStrategy strategy, DuelMover mover, DuelField field) {
                this.strategy = strategy;
                this.gs = strategy.gs;
                this.wm = strategy.wm;
                this.aimWaves = wm.aimWaves;
                this.field = field;
                this.mover = mover;
                this.shadowScorer = new DuelShadowScorer(mover.surfer);
                this.mainNN = new ResidualMLP(NUM_FEATURES, 36, 24, NUM_BINS, 0.0085, 0.85, 1.5e-4, 13371L);
                this.antiSurfNN = new ResidualMLP(NUM_FEATURES, 36, 24, NUM_BINS, 0.013, 0.82, 2.0e-4, 0x55AA1L);

                this.mainModel = new DuelKnnAimModel("Main+NN", new DuelWaveKNN<>(
                        new int[]{F_POWER, F_VIRTUALITY, F_BFT, F_ACCEL, F_VEL, F_VEL8, F_ADVDIR, F_DIRCHANGE, F_DECEL,
                                F_DIST20, F_MIRROR, F_MAEWALL_A, F_MAEWALL_R, F_STICK_A, F_STICK_R, F_STICK_A2, F_STICK_R2,
                                F_STICK_A0, F_STICK_R0, F_SHOTS},
                        new double[][]{
                                {0.6451, 0.0221, 0.3791}, {0.6586, 0.5277, 0.7128}, {3.8637, 0.0721, 0.5527},
                                {6.1880, 0.0179, 0.1242}, {1.5331, 0.3616, 0.4985}, {0.7015, 0.3663, 1.3652},
                                {0.9362, 1.1348, 1.6805}, {0.7125, 0.0178, 0.3897}, {0.5285, 0.0228, 0.2664},
                                {0.4369, 0.5886, 1.1668}, {0.3591, 0.3235, 1.2803}, {2.3051, 0.2179, 1.4084},
                                {1.0039, 0.0585, 1.7278}, {1.9669, 0.3157, 1.6041}, {0.5608, 0.0414, 0.5860},
                                {1.4668, 0.1155, 0.2835}, {0.0646, 0.3137, 0.0688}, {0.0837, 0.0183, 1.0184},
                                {0.2553, 0.1974, 1.1975}, {0.6133, 0.0291, 0.4828}},
                        -0.6551, 5.0, 180, 30000), mainNN);

                this.antiSurferModel = new DuelKnnAimModel("AntiSurf+NN", new DuelWaveKNN<>(
                        new int[]{F_VIRTUALITY, F_BFT, F_ACCEL, F_VEL, F_VEL8, F_ADVDIR, F_DIRCHANGE, F_DECEL,
                                F_DIST10, F_MIRROR, F_MAEWALL_A, F_MAEWALL_R, F_STICK_A, F_STICK_R, F_STICK_A2,
                                F_DIDHIT, F_DIDCOLLIDE},
                        new double[][]{
                                {0.9153, 0.0360, 0.6818}, {3.7350, 0.0171, 1.5420}, {5.2902, 0.3806, 0.2463},
                                {1.3547, 0.4297, 0.4006}, {0.3843, 0.1186, 0.8882}, {0.6976, 0.6359, 1.6764},
                                {0.7867, 0.0168, 0.1116}, {1.4397, 0.0128, 0.2504}, {0.0669, 0.5042, 0.7368},
                                {0.0610, 0.1139, 1.0781}, {2.3476, 0.3259, 1.3857}, {1.3820, 0.3746, 1.3689},
                                {0.3754, 0.7164, 0.5154}, {0.4717, 0.0613, 1.2691}, {0.8256, 0.0157, 0.3642},
                                {2.1621, 0.1432, 1.1444}, {0.8559, 0.8645, 1.8590}},
                        -0.8611, 5.0, 100, 30000), antiSurfNN);

                // Full-Capacity 21D Surfer-State Anti-Surfer Expert (right-sized for fast RoboRumble CPU & low heap!)
                this.antiSurfDeepModel = new DuelKnnAimModel("AntiSurfDeep", new DuelWaveKNN<>(
                        new int[]{F_VIRTUALITY, F_POWER, F_BFT, F_ACCEL, F_VEL, F_LATVEL, F_ADVDIR, F_DIRCHANGE, F_DECEL,
                                F_DIST5, F_DIST10, F_TURN_RATE, F_CURGF, F_ACTIVE_WAVES, F_MAEWALL_A, F_MAEWALL_R,
                                F_STICK_A, F_STICK_R, F_DIDHIT, F_LAST_HIT_GF, F_HIT_RECENCY},
                        new double[][]{
                                {1.4}, {0.85}, {3.9}, {4.5}, {1.3}, {1.9}, {1.3}, {1.2}, {1.4},
                                {1.4}, {0.7}, {1.8}, {2.2}, {1.5}, {2.4}, {1.4},
                                {0.9}, {0.8}, {2.0}, {1.6}, {0.9}},
                        -0.88, 5.0, 95, 28000), null);

                // Complementary L2 Squared-Euclidean Anti-Surfer Expert + SwiGLU cross-attention (distinct L2 Voronoi geometry!)
                this.euclidAntiModel = new DuelKnnAimModel("EuclidAS+NN", new DuelWaveKNN<>(
                        new int[]{F_VIRTUALITY, F_POWER, F_BFT, F_ACCEL, F_VEL, F_LATVEL, F_ADVDIR, F_DIRCHANGE, F_DECEL,
                                F_DIST5, F_DIST10, F_TURN_RATE, F_CURGF, F_ACTIVE_WAVES, F_MAEWALL_A, F_MAEWALL_R,
                                F_STICK_A, F_STICK_R, F_DIDHIT},
                        new double[][]{
                                {1.3}, {0.8}, {3.2}, {3.6}, {1.4}, {1.8}, {1.4}, {1.3}, {1.4},
                                {1.4}, {0.9}, {1.7}, {2.0}, {1.4}, {2.2}, {1.4},
                                {1.0}, {0.9}, {1.9}},
                        -0.38, 4.5, 85, 22000, true), antiSurfNN);

                this.stealthModel = new DuelKnnAimModel("StealthClean", new DuelWaveKNN<>(
                        new int[]{F_BFT, F_ACCEL, F_VEL, F_LATVEL, F_ADVDIR, F_DIRCHANGE, F_DECEL,
                                F_DIST10, F_TURN_RATE, F_ORBWALL_A, F_ORBWALL_R, F_MAEWALL_A, F_MAEWALL_R, F_STICK_A, F_STICK_R},
                        new double[][]{
                                {3.8}, {4.2}, {1.6}, {2.4}, {1.4}, {1.3}, {1.1},
                                {1.1}, {1.8}, {2.2}, {1.8}, {2.6}, {1.8}, {2.4}, {2.0}},
                        -0.72, 4.0, 42, 12000), null);

                // Fast-converging 11D Stealth Wall-Smoothing Orbit KNN (captures exact forward vs reverse wall-stick reversals!)
                this.stealthFastModel = new DuelKnnAimModel("StealthFast", new DuelWaveKNN<>(
                        new int[]{F_BFT, F_VEL, F_LATVEL, F_ACCEL, F_ADVDIR, F_DIRCHANGE, F_TURN_RATE,
                                F_MAEWALL_A, F_MAEWALL_R, F_STICK_A, F_STICK_R},
                        new double[][]{
                                {3.8}, {1.5}, {2.6}, {3.4}, {1.4}, {1.4}, {1.6},
                                {2.8}, {2.0}, {2.6}, {2.2}},
                        -0.62, 3.5, 24, 6000), null);

                this.experts = new DuelKnnAimModel[]{mainModel, antiSurferModel, antiSurfDeepModel, euclidAntiModel};
                this.firingModel = mainModel;
            }

            String activeModelName() {
                return lastChosenExpert;
            }

            void onRoundStart() {
                hasFired = false;
                isShadowing = false;
                midRoundEntry = false;
                bulletPower = 0.15;
                lastPifRecordTime = -1L;
                stationaryStreak = 0;
                prevStationaryStreak = 0;
                lastMyHitTime = -999L;
                reactiveDodgeActive = false;
                steadyMotionTicks = 0;
                prevEnVel = 0.0;
                prevEnDH = 0.0;
                lastEnemyFireTick = -999L;
                lastAnyDamageTick = 0L;
                prevMyEnergyForDmg = 100.0;
                prevEnEnergyForDmg = 100.0;
                lastShadowRatio = 1.0;
                enemyShielding = false;
                roundRealFired = 0;
                roundShieldCollides = 0;
                consecShieldCollides = 0;
                consecCleanReal = 0;
                shieldCollideEma = enemyShieldSuspected ? 0.30 : 0.0;
                lastShieldCollideTime = -999L;
                shieldAimNoiseRad = 0.0;
            }

            private double sampleShieldNoise(double dist) {
                // Edge-skimming + occasional decoy angular noise to bypass enemy bullet-shield intercept rays
                // while still clipping the enemy's 36px body and disrupting angle predictors.
                double halfBotAng = Math.atan2(18.0, Math.max(120.0, dist));
                double sign = (Math.random() < 0.5) ? 1.0 : -1.0;
                double mag = (Math.random() < 0.75)
                        ? halfBotAng * (0.55 + 0.60 * Math.random())
                        : halfBotAng * (1.15 + 0.95 * Math.random());
                return sign * clip(mag, 0.018, 0.14);
            }

            /** Exact Robocode physics iterative Circular/Linear predictor with T+1 sync & exact wall collision stop!
             *  Returns [aimBearingRad, willHitWallFlag (1.0 or 0.0), flightTicks]. */
            private double[] predictExactCircularWall(DuelWaveWithFeatures w, int preLeadTicks) {
                DuelBotState es = w.enemyState;
                DuelBotState pes = w.prevEnemyState;
                double v = es.velocity;
                double pv = pes.velocity;
                double minX = 18.0, maxX = field.width - 18.0;
                double minY = 18.0, maxY = field.height - 18.0;
                if (Math.abs(v) < 0.05 && Math.abs(pv) < 0.05) {
                    double b0 = DuelGeom.absBearing(w.source, es.location);
                    double ft0 = es.location.distance(w.source) / Math.max(1.0, w.speed);
                    return new double[]{b0, 0.0, ft0};
                }
                double turnRate = Utils.normalRelativeAngle(es.heading - pes.heading);
                double x = es.location.x;
                double y = es.location.y;
                double h = es.heading;
                double accel = v - pv;
                boolean hitWall = false;

                // Advance enemy state by preLeadTicks (T -> T+1 when aiming 1 tick before firing!)
                for (int p = 0; p < preLeadTicks; p++) {
                    if (Math.abs(accel) > 0.5 && Math.abs(v) < 7.99 && Math.abs(v) > 0.01) {
                        v = clip(v + (accel > 0 ? 1.0 : -1.0), -8.0, 8.0);
                    }
                    h = Utils.normalAbsoluteAngle(h + turnRate);
                    double nx = x + Math.sin(h) * v;
                    double ny = y + Math.cos(h) * v;
                    if (nx < minX || nx > maxX || ny < minY || ny > maxY) {
                        x = clip(nx, minX, maxX);
                        y = clip(ny, minY, maxY);
                        v = 0.0;
                        turnRate = 0.0;
                        hitWall = true;
                    } else {
                        x = nx;
                        y = ny;
                    }
                }

                int flightTicks = 1;
                for (int t = 1; t <= 90; t++) {
                    flightTicks = t;
                    if (t <= 2 && Math.abs(accel) > 0.5 && Math.abs(v) < 7.99 && Math.abs(v) > 0.01) {
                        v = clip(v + (accel > 0 ? 1.0 : -1.0), -8.0, 8.0);
                    }
                    h = Utils.normalAbsoluteAngle(h + turnRate);
                    double nx = x + Math.sin(h) * v;
                    double ny = y + Math.cos(h) * v;
                    if (nx < minX || nx > maxX || ny < minY || ny > maxY) {
                        x = clip(nx, minX, maxX);
                        y = clip(ny, minY, maxY);
                        v = 0.0;
                        turnRate = 0.0;
                        hitWall = true;
                    } else {
                        x = nx;
                        y = ny;
                    }
                    if (Point2D.distance(w.source.x, w.source.y, x, y) <= (t - 0.5) * w.speed) {
                        break;
                    }
                }
                double aimBear = DuelGeom.absBearing(w.source, new Point2D.Double(x, y));
                return new double[]{aimBear, hitWall ? 1.0 : 0.0, flightTicks};
            }

            private double predictExactCircularWallGF(DuelWaveWithFeatures w) {
                double[] res = predictExactCircularWall(w, 1);
                return w.getGF(Utils.normalRelativeAngle(res[0] - w.absoluteBearing));
            }

            /** 64-Tick Wall-Aware Play-It-Forward Pattern Matching expert (masters VelociRobot, Target, Walls, Crazy!). */
            private double[] predictDuelPif(DuelWaveWithFeatures w, int preLeadTicks, int headOffset) {
                double[] res = duelPif.predictBearing(w, field, preLeadTicks, headOffset);
                if (res != null) return res;
                double[] c = predictExactCircularWall(w, preLeadTicks);
                return new double[]{c[0], 0.0};
            }

            private double predictDuelPifGF(DuelWaveWithFeatures w) {
                double[] res = predictDuelPif(w, 1, 1);
                return w.getGF(Utils.normalRelativeAngle(res[0] - w.absoluteBearing));
            }

            void aim(AdvancedRobot bot) {
                DuelBotState ms = gs.myState;
                if (ms == null || gs.enemyState == null) return;
                if (gs.enemyFiredLastTick) lastEnemyFireTick = gs.gameTime;
                if (ms.energy < prevMyEnergyForDmg - 0.35 || gs.enemyState.energy < prevEnEnergyForDmg - 0.35) {
                    lastAnyDamageTick = gs.gameTime;
                }
                prevMyEnergyForDmg = ms.energy;
                prevEnEnergyForDmg = gs.enemyState.energy;

                // Track enemy pivot-in-place and reactive post-hit dodge bursts (100% general kinematics!)
                double enDHNow = 0.0;
                if (gs.enemyIsAlive && gs.enemyHistory.size() >= 2) {
                    DuelBotState e0 = gs.enemyState;
                    DuelBotState e1 = gs.enemyHistory.get(1);
                    enDHNow = Math.abs(Utils.normalRelativeAngle(e0.heading - e1.heading));
                    if (gs.gameTime != lastPifRecordTime) {
                        double dH = Utils.normalRelativeAngle(e0.heading - e1.heading);
                        double minW = Math.min(Math.min(e0.location.x - 18.0, field.width - 18.0 - e0.location.x),
                                Math.min(e0.location.y - 18.0, field.height - 18.0 - e0.location.y));
                        double moveH = (e0.velocity < -0.01) ? Utils.normalAbsoluteAngle(e0.heading + Math.PI) : e0.heading;
                        double sinM = Math.sin(moveH), cosM = Math.cos(moveH);
                        double dxW = (sinM > 1e-6) ? (field.width - 18.0 - e0.location.x) / sinM
                                : (sinM < -1e-6) ? (18.0 - e0.location.x) / sinM : 1000.0;
                        double dyW = (cosM > 1e-6) ? (field.height - 18.0 - e0.location.y) / cosM
                                : (cosM < -1e-6) ? (18.0 - e0.location.y) / cosM : 1000.0;
                        double fwdW = clip(Math.min(dxW, dyW) / 220.0, 0.0, 1.0);
                        boolean cont = (e0.gameTime - e1.gameTime == 1L) && (lastPifRecordTime == gs.gameTime - 1L);
                        duelPif.record(e0.velocity, dH, fwdW, clip(minW / 180.0, 0.0, 1.0), cont);
                        lastPifRecordTime = gs.gameTime;
                        prevStationaryStreak = stationaryStreak;
                        if (Math.abs(e0.velocity) < 0.05 && enDHNow < 0.015) {
                            stationaryStreak++;
                        } else {
                            stationaryStreak = 0;
                        }
                        // General kinematic steady-segment duration tracker (measures arc/cruise length before flips!)
                        boolean steadyNow = cont && Math.abs(e0.velocity) > 0.15
                                && Math.abs(e0.velocity - prevEnVel) < 0.15
                                && Math.abs(dH - prevEnDH) < 0.035;
                        if (steadyNow) {
                            steadyMotionTicks++;
                        } else {
                            if (steadyMotionTicks >= 12) {
                                avgSegmentTicks = (segCount == 0)
                                        ? steadyMotionTicks
                                        : (0.65 * avgSegmentTicks + 0.35 * steadyMotionTicks);
                                if (steadyMotionTicks >= 16) {
                                    minSegmentTicks = (segCount == 0)
                                            ? steadyMotionTicks
                                            : Math.min(minSegmentTicks * 1.03, steadyMotionTicks);
                                }
                                segCount++;
                            }
                            steadyMotionTicks = 0;
                        }
                        prevEnVel = e0.velocity;
                        prevEnDH = dH;
                    }
                }
                boolean enemyPivoting = gs.enemyIsAlive && Math.abs(gs.enemyState.velocity) < 0.5 && enDHNow > 0.02;
                boolean enemyBraking = gs.enemyIsAlive && gs.enemyHistory.size() >= 2
                        && Math.abs(gs.enemyState.velocity) > 0.05
                        && Math.abs(gs.enemyState.velocity) < Math.abs(gs.enemyHistory.get(1).velocity) - 0.5;
                boolean trulyStationary = gs.enemyIsAlive && stationaryStreak >= 2 && !enemyPivoting;

                if (mover.stealthActive && !stealthGunReset) {
                    stealthGunReset = true;
                    stealthModelHitEma = 0.45;
                    stealthFastHitEma = 0.50;
                }

                for (DuelAimWave w : aimWaves.update(gs.enemyState)) {
                    if (gs.enemyIsAlive) {
                        if (w.didHit) {
                            lastMyHitTime = gs.gameTime;
                            if (prevStationaryStreak >= 5 || stationaryStreak >= 5) {
                                reactiveDodgeActive = true;
                            }
                        }
                        DuelRange gfr = w.hitGFRange();
                        double mid = gfr.middle();
                        double hw = Math.max(0.04, 0.5 * (gfr.end - gfr.start));
                        // Evaluate ExactCircularWall & SymbolicPIF on ALL waves (virtual + real) for instant Round-0 lock!
                        if (!Double.isNaN(w.circPredGF) && !Double.isNaN(w.pifPredGF)) {
                            double hitC = (w.circPredGF >= gfr.start && w.circPredGF <= gfr.end) ? 1.0 : 0.0;
                            double hitP = (w.pifPredGF >= gfr.start && w.pifPredGF <= gfr.end) ? 1.0 : 0.0;
                            double wRate = w.hasBullet ? 0.14 : 0.06;
                            circHitEma = (1.0 - wRate) * circHitEma + wRate * hitC;
                            if (w.circClean) {
                                double cRate = w.hasBullet ? 0.18 : 0.08;
                                cleanCircHitEma = (1.0 - cRate) * cleanCircHitEma + cRate * hitC;
                            }
                            pifHitEma = (1.0 - wRate) * pifHitEma + wRate * hitP;
                            expertObs++;
                        }
                        // Online 4-Expert Hedge / MoE Bandit reward update on real bullet waves BEFORE training models on w!
                        if (w.hasBullet) {
                            if (!w.didCollide) {
                                consecShieldCollides = 0;
                                consecCleanReal++;
                                shieldCollideEma *= 0.72;
                                if (enemyShielding && (consecCleanReal >= 4 || (consecCleanReal >= 3 && shieldCollideEma < 0.20))) {
                                    enemyShielding = false;
                                }
                            }
                            if (w.isStealthShot) {
                                mover.logStealthOutcome(w.didHit);
                                if (!Double.isNaN(w.expertPredGF[0])) {
                                    double hitS = (w.expertPredGF[0] >= gfr.start && w.expertPredGF[0] <= gfr.end) ? 1.0 : 0.0;
                                    stealthModelHitEma = 0.85 * stealthModelHitEma + 0.15 * hitS;
                                }
                                if (!Double.isNaN(w.expertPredGF[1])) {
                                    double hitF = (w.expertPredGF[1] >= gfr.start && w.expertPredGF[1] <= gfr.end) ? 1.0 : 0.0;
                                    stealthFastHitEma = 0.85 * stealthFastHitEma + 0.15 * hitF;
                                }
                            }
                            if (w.didHit) {
                                lastEnemyRealHitGF = mid;
                                lastEnemyRealHitTime = gs.gameTime;
                            }
                            boolean anyValid = false;
                            for (int k = 0; k < experts.length; k++) {
                                double pgf = w.expertPredGF[k];
                                if (Double.isNaN(pgf)) continue;
                                anyValid = true;
                                double hitK = (pgf >= gfr.start && pgf <= gfr.end) ? 1.0 : 0.0;
                                double dk = (pgf - mid) / hw;
                                double rewK = (hitK > 0.5) ? 1.0 : (0.40 * Math.exp(-0.5 * dk * dk));
                                expertHitEma[k] = 0.92 * expertHitEma[k] + 0.08 * hitK;
                                moeEma[k] = 0.94 * moeEma[k] + 0.06 * rewK;
                            }
                            if (anyValid) {
                                moeRealObs++;
                                boolean surferRegime = !mover.stealthActive && gs.myHitRate.hitRateInBounds(0.0, 0.13);
                                double maxLog = Double.NEGATIVE_INFINITY;
                                double[] logs = new double[experts.length];
                                for (int k = 0; k < experts.length; k++) {
                                    double prior = (k == 0) ? (surferRegime ? -0.25 : 0.25) : (surferRegime ? 0.15 : -0.10);
                                    logs[k] = 14.0 * moeEma[k] + prior;
                                    if (logs[k] > maxLog) maxLog = logs[k];
                                }
                                double sW = 0.0;
                                for (int k = 0; k < experts.length; k++) {
                                    moeWeights[k] = Math.exp(logs[k] - maxLog);
                                    sW += moeWeights[k];
                                }
                                for (int k = 0; k < experts.length; k++) moeWeights[k] /= Math.max(1e-12, sW);
                            }
                        }
                        mainModel.train(w, true);
                        antiSurferModel.train(w, w.hasBullet || w.virtuality <= 1.0);
                        antiSurfDeepModel.train(w, false);
                        euclidAntiModel.train(w, false);
                        if ((mover.stealthActive || w.isStealthShot) && (w.hasBullet || (gs.gameTime & 1L) == 0L)) {
                            stealthModel.train(w, false);
                            stealthFastModel.train(w, false);
                            stealthTrainedWaves++;
                        }
                        if (!w.didHit && (w.hasBullet || (w.virtuality == 0.0 && w.didCollide))) {
                            gs.myHitRate.logShotPassed(w.power);
                        }
                    }
                }

                if (reactiveDodgeActive && ((trulyStationary && stationaryStreak >= 3 && gs.gameTime - lastMyHitTime >= 6L)
                        || (gs.gameTime - lastMyHitTime > 30L))) {
                    reactiveDodgeActive = false;
                }

                double[] bpRes = DuelBulletPowerSelector.bestBulletPowerAndWinProb(gs, strategy, field, midRoundEntry);
                lastWinProb = bpRes[1];
                boolean exactDominant = (expertObs >= 5 && Math.max(circHitEma, pifHitEma) >= 0.70);
                double distNow = ms.distance(gs.enemyState);
                double enHrNow0 = gs.enemyHitRate.getHitRate();
                double prefDistNow = strategy.preferredDistance();
                boolean safeDominance = gs.enemyIsAlive && !midRoundEntry
                        && (enHrNow0 < 0.015 || (strategy.antiHOT && enHrNow0 < 0.030))
                        && ms.energy > 28.0 && (gs.enemyHitRate.getShots() >= 2 || !gs.enemyFiredThisRound || gs.gameTime > 20L);

                double curP = Math.min((firingModel.hasData() || exactDominant || midRoundEntry) ? 3.0 : 1.99, bpRes[0]);
                // In Dynamic Stealth Wall-Masked mode, fire 2.95-power bullets synchronized with sub-2.0 -> 2.96 wall-impact acceleration
                // (|curV| <= 1.99 defeats >2.0 wall-damage estimators; totalDrop >= 3.34 > 3.01 masks wave detection against energy-drop surfers)
                if (mover.stealthActive && gs.enemyIsAlive) {
                    double desiredStealthP = (gs.enemyState.energy <= 14.0) ? 2.75 : 2.95;
                    curP = clip(desiredStealthP, 0.1, Math.max(0.1, ms.energy - 0.55));
                    bulletPower = curP;
                }

                // Against 0%-hit-rate opponents: lethal-capped high power when stationary/locked, fast crisp bullets when segmented!
                boolean segmentedMover = (segCount >= 1 && avgSegmentTicks >= 18.0 && avgSegmentTicks <= 65.0);
                if (safeDominance) {
                    double killE = gs.enemyState.energy;
                    double minKP = (killE > 4.0) ? ((killE + 2.0) / 6.0) : (killE / 4.0);
                    if (trulyStationary || distNow < 160.0) {
                        curP = clip(Math.min(2.99, Math.max(0.1, minKP + 0.005)), 0.1, Math.min(2.99, ms.energy - 0.1));
                    } else if (segmentedMover && !(lastPifConf >= 0.78 && pifHitEma >= 0.72)) {
                        double fastCap = (distNow > 320.0) ? 0.90 : 1.30;
                        curP = clip(Math.min(fastCap, Math.max(0.1, minKP + 0.005)), 0.1, Math.min(fastCap, ms.energy - 0.1));
                    } else if (distNow <= 385.0) {
                        double cap = (lastPifConf >= 0.72 && pifHitEma >= 0.65) ? 2.45 : 1.65;
                        curP = clip(Math.min(cap, Math.max(0.1, minKP + 0.005)), 0.1, Math.min(cap, ms.energy - 0.1));
                    } else {
                        curP = clip(Math.min(1.25, Math.max(0.1, minKP + 0.005)), 0.1, Math.min(1.25, ms.energy - 0.1));
                    }
                    // Also clamp active bulletPower immediately so lethal last-hit bullets never overkill!
                    if (bulletPower > curP + 0.25 && killE < 16.0) {
                        bulletPower = curP;
                    }
                }
                if (enemyShielding && gs.gameTime - lastShieldCollideTime > 150L && consecCleanReal >= 2) {
                    enemyShielding = false;
                }
                boolean antiEnemyShield = enemyShielding && gs.enemyIsAlive && !mover.stealthActive && !strategy.ram;
                boolean applyShieldNoise = antiEnemyShield && (ms.energy <= gs.enemyState.energy);
                if (antiEnemyShield) {
                    if (ms.energy > gs.enemyState.energy) {
                        // Enemy is bullet shielding and we hold the energy lead -> reduce bullet power to minimum (0.1)!
                        curP = 0.1;
                        bulletPower = 0.1;
                    } else if (Math.abs(shieldAimNoiseRad) < 1e-6) {
                        shieldAimNoiseRad = sampleShieldNoise(distNow);
                    }
                }
                if (!gs.enemyIsAlive) {
                    curP = (ms.energy > 1.0 && !mover.stealthLocked) ? 0.1 : 0.0;
                } else if (strategy.ram) {
                    curP = 0.0;
                }

                // Zero-waste firing discipline when dominating a 0%-hit-rate opponent:
                // 1) NEVER fire overkill bullets while lethal airborne damage is already in flight!
                // 2) Keep 1 real bullet in flight at a time so reactive post-hit dodges and overkill never waste shots!
                // 3) ALWAYS wait out in-place body pivots (corner/post-hit turns) and reactive post-hit dodge bursts!
                // 4) Hold briefly during braking/acceleration, impending periodic segment flips, or predicted wall collisions!
                boolean pifLockedNow = (duelPif.count >= 45 && lastPifConf >= 0.72 && pifHitEma >= 0.65);
                double safeSegHorizon = Math.min(avgSegmentTicks * 0.85, minSegmentTicks + 2.0);
                boolean nearSegmentFlipNow = segmentedMover && !trulyStationary && !pifLockedNow
                        && (steadyMotionTicks + lastCircFlightTicks + 3.0 > safeSegHorizon);
                boolean holdForPrecision = false;
                boolean trueRamNow = strategy.ram || (strategy.antiRam && strategy.ramScore.get() > 0.72 && distNow < 150.0);
                boolean stealthHoldGate = (mover.stealthActive
                        || (mover.stealthLocked && !mover.stealthDisabled && ms.energy > 3.50 && !trueRamNow))
                        && gs.enemyIsAlive;
                if (stealthHoldGate) {
                    holdForPrecision = !mover.stealthFireNow;
                } else if (safeDominance && !antiEnemyShield) {
                    double airborneDmg = 0.0;
                    int airborneRealCount = 0;
                    for (DuelAimWave aw : aimWaves.waves) {
                        if (aw.hasBullet && !aw.didHit && !aw.didCollide) {
                            airborneRealCount++;
                            airborneDmg += DuelPhysics.bulletDamage(aw.power);
                        }
                    }
                    boolean lowVelTransition = !trulyStationary && steadyMotionTicks < 1
                            && Math.abs(gs.enemyState.velocity) > 0.05 && Math.abs(gs.enemyState.velocity) < 3.5;
                    if (airborneRealCount > 0 && airborneDmg >= gs.enemyState.energy - 0.01 && gs.gameTime < 1500L) {
                        holdForPrecision = true;
                    } else if (airborneRealCount > 0 && gs.gameTime < 1400L) {
                        holdForPrecision = true;
                    } else if ((enemyPivoting || reactiveDodgeActive) && gs.gameTime < 1400L) {
                        holdForPrecision = true;
                    } else if ((enemyBraking || lowVelTransition || (!trulyStationary && steadyMotionTicks < 1 && Math.abs(gs.enemyState.velocity) > 0.05 && !pifLockedNow))
                            && gs.gameTime < 1300L) {
                        holdForPrecision = true;
                    } else if (nearSegmentFlipNow && gs.gameTime < 1300L) {
                        holdForPrecision = true;
                    } else if (prefDistNow < 400.0 && distNow > prefDistNow + 60.0 && !trulyStationary && !pifLockedNow && gs.gameTime < 220L) {
                        holdForPrecision = true;
                    } else if (lastCircWillHitWall && distNow > 115.0 && Math.abs(gs.enemyState.velocity) > 0.5
                            && !pifLockedNow && gs.gameTime < 1200L) {
                        holdForPrecision = true;
                    }
                }

                boolean doFire = false;
                double maxGunErr = (mover.stealthActive && mover.stealthFireNow) ? 0.035 : 0.001;
                if (!holdForPrecision
                        && (curP >= ms.energy || (ms.energy - bulletPower) / Math.max(1e-6, ms.energy - curP) > 0.9)
                        && curP > 0.099999 && bulletPower > 0.099999 && ms.gunHeat <= 0.0
                        && Math.abs(bot.getGunTurnRemainingRadians()) < maxGunErr
                        && (gs.enemyIsAlive || isShadowing)) {
                    Bullet b = bot.setFireBullet(bulletPower);
                    if (b != null) {
                        hasFired = true;
                        doFire = true;
                        roundRealFired++;
                        if (applyShieldNoise) {
                            shieldAimNoiseRad = sampleShieldNoise(distNow);
                        }
                        gs.onFire(bulletPower);
                        wm.onFire(new DuelBullet(new Point2D.Double(bot.getX(), bot.getY()),
                                bot.getGunHeadingRadians(), DuelPhysics.bulletSpeed(bulletPower), bot.getTime()));
                    }
                }

                int liveRealWaves = 0;
                for (DuelAimWave aw0 : aimWaves.waves) {
                    if (aw0.hasBullet && !aw0.didHit && !aw0.didCollide) liveRealWaves++;
                }
                double liveWavesNorm = clip(liveRealWaves / 3.0, 0.0, 1.0);

                boolean spawnVirtualNow = (gs.cpuGuardLevel == 0);
                if ((doFire || (hasFired && spawnVirtualNow)) && bulletPower > 0.099999 && gs.myHistory.size() >= 2 && gs.enemyHistory.size() >= 2) {
                    DuelAimWave aw = new DuelAimWave(field, aimWaves, gs.myHistory, gs.enemyHistory,
                            bulletPower, doFire, bot.getGunHeadingRadians());
                    aw.lastRealHitGF = lastEnemyRealHitGF;
                    aw.lastHitRecency = clip((gs.gameTime - lastEnemyRealHitTime) / 100.0, 0.0, 1.0);
                    aw.activeRealWavesNorm = liveWavesNorm;
                    boolean evalWaveExperts = (gs.cpuGuardLevel == 0)
                            && (doFire || expertObs < 12 || pifHitEma >= 0.35 || circHitEma >= 0.35 || (gs.gameTime & 7L) == 0L);
                    if (evalWaveExperts) {
                        aw.circPredGF = predictExactCircularWallGF(aw);
                        aw.circClean = (steadyMotionTicks >= 1 && !lastCircWillHitWall && !nearSegmentFlipNow);
                        aw.pifPredGF = predictDuelPifGF(aw);
                    }
                    aw.isStealthShot = (doFire && mover.stealthActive);
                    aw.wasShadowShot = (doFire && isShadowing);
                    if (doFire) {
                        for (int k = 0; k < experts.length; k++) {
                            aw.expertPredGF[k] = lastExpertPredGF[k];
                        }
                    }
                    aimWaves.add(aw);
                }
                bulletPower = curP;
                lastBulletPower = Math.max(0.0, curP);

                bot.setTurnGunRightRadians(gs.getMyState(1).offset(gs.enemyState, bot.getGunHeadingRadians()));
                int ticksUntilFire = (int) Math.ceil(ms.gunHeat / Math.max(0.01, field.gunCoolingRate));
                if (!doFire && ticksUntilFire <= 3) {
                    List<DuelBotState> myNextH = new ArrayList<>(gs.myHistory.size() + 1);
                    myNextH.add(gs.getMyState(1));
                    myNextH.addAll(gs.myHistory);
                    List<DuelBotState> enNextH = new ArrayList<>(gs.enemyHistory.size() + 1);
                    enNextH.add(gs.enemyState);
                    enNextH.addAll(gs.enemyHistory);

                    DuelWaveWithFeatures w = new DuelWaveWithFeatures(field, aimWaves, myNextH, enNextH,
                            Math.max(0.1, bulletPower), true);
                    w.lastRealHitGF = lastEnemyRealHitGF;
                    w.lastHitRecency = clip((gs.gameTime - lastEnemyRealHitTime) / 100.0, 0.0, 1.0);
                    w.activeRealWavesNorm = liveWavesNorm;

                    int leadT = (ticksUntilFire <= 1) ? 1 : 0;
                    double[] circRes = predictExactCircularWall(w, leadT);
                    double circBearing = circRes[0];
                    lastCircWillHitWall = (circRes[1] > 0.5);
                    lastCircFlightTicks = circRes[2];
                    double circGF = w.getGF(Utils.normalRelativeAngle(circBearing - w.absoluteBearing));
                    boolean needPifNow = gs.enemyIsAlive && !trulyStationary && duelPif.count >= 40
                            && (ticksUntilFire <= 1 || "SymPIF".equals(lastChosenExpert))
                            && (gs.cpuGuardLevel == 0 || pifHitEma >= 0.45)
                            && (expertObs < 12 || pifHitEma >= 0.35 || (ticksUntilFire == 0 && (gs.gameTime & 3L) == 0L));
                    double[] pifRes = needPifNow ? predictDuelPif(w, leadT, 0) : new double[]{circBearing, 0.0};
                    double pifBearing = pifRes[0];
                    lastPifConf = pifRes[1];
                    double pifGF = w.getGF(Utils.normalRelativeAngle(pifBearing - w.absoluteBearing));
                    lastCircPredGF = circGF;
                    lastPifPredGF = pifGF;

                    // Determine if ExactCircularWall or 64-Tick Phase-Locked PIF strictly dominates neural-KNN!
                    double bestNnHit = 0.0;
                    for (int k = 0; k < experts.length; k++) {
                        if (expertHitEma[k] > bestNnHit) bestNnHit = expertHitEma[k];
                    }
                    if (mover.stealthActive && stealthTrainedWaves >= 12) {
                        bestNnHit = stealthModelHitEma;
                    }
                    boolean stationaryNow = trulyStationary;
                    boolean stealthMicroTwitch = mover.stealthActive && gs.enemyIsAlive
                            && gs.enemyHistory.size() >= 11
                            && Math.abs(gs.enemyState.velocity) <= 2.5
                            && gs.enemyState.location.distance(gs.enemyHistory.get(10).location) < 18.0;
                    boolean usePif = gs.enemyIsAlive && !stationaryNow && !stealthMicroTwitch && duelPif.count >= 40 && lastPifConf >= 0.45
                            && ((expertObs >= 6 && pifHitEma >= 0.55 && pifHitEma >= bestNnHit + 0.02 && pifHitEma >= circHitEma - 0.03)
                            || (lastPifConf >= 0.80 && pifHitEma >= 0.42 && pifHitEma >= bestNnHit));
                    boolean useCirc = gs.enemyIsAlive && !usePif
                            && (stationaryNow
                            || (!firingModel.hasData() && !midRoundEntry)
                            || (mover.stealthActive && (stealthTrainedWaves < 12 || (stealthModelHitEma < 0.42 && steadyMotionTicks >= 2 && !lastCircWillHitWall)))
                            || (steadyMotionTicks >= 1 && !lastCircWillHitWall && cleanCircHitEma >= 0.52 && (safeDominance || cleanCircHitEma >= bestNnHit + 0.06))
                            || (expertObs >= 4 && circHitEma >= 0.62 && circHitEma >= bestNnHit + 0.02));

                    // Warm-start Melee 1v1 endgames with our already-trained Dual-Tree 2D DC-PIF gun until 1v1 KNN matures!
                    if (midRoundEntry && gs.enemyIsAlive && meleeFallbackPif != null
                            && (!firingModel.hasData() || expertObs < 6) && meleeFallbackPif.tapeCount >= 25) {
                        double mPifGF = meleeWarmStartGF(bot, w);
                        pointGun(bot, w, mPifGF, applyShieldNoise);
                        isShadowing = false;
                        lastChosenExpert = "MeleePIF";
                    } else if (stealthMicroTwitch) {
                        // Enemy is stationary / micro-twitching in place (< 18px net displacement over 10 ticks):
                        // aim dead-center (GF=0) to avoid chasing ±1.0 velocity twitches and prevent gun-turn jitter!
                        double hotBear = DuelGeom.absBearing(w.source, gs.enemyState.location);
                        aimAtBearing(bot, hotBear, false);
                        isShadowing = false;
                        lastChosenExpert = "StealthLock";
                    } else if (usePif) {
                        // Aim directly at unclamped exact continuous PIF bearing (zero MAE clamping error!)
                        aimAtBearing(bot, pifBearing, applyShieldNoise);
                        isShadowing = false;
                        lastChosenExpert = "SymPIF";
                        if (ticksUntilFire == 0 && gs.cpuGuardLevel == 0) {
                            for (int k = 0; k < experts.length; k++) {
                                lastExpertPredGF[k] = (k == 0 && mover.stealthActive && stealthModel.hasData())
                                        ? stealthModel.getAimGFFast(w)
                                        : (experts[k].hasData() ? experts[k].getAimGFFast(w) : circGF);
                            }
                        }
                    } else if (useCirc) {
                        // Aim directly at unclamped exact continuous bearing (zero MAE clamping error!)
                        aimAtBearing(bot, circBearing, applyShieldNoise);
                        isShadowing = false;
                        lastChosenExpert = "ExactCirc";
                        if (ticksUntilFire == 0 && gs.cpuGuardLevel == 0) {
                            for (int k = 0; k < experts.length; k++) {
                                lastExpertPredGF[k] = (k == 0 && mover.stealthActive && stealthModel.hasData())
                                        ? stealthModel.getAimGFFast(w)
                                        : (experts[k].hasData() ? experts[k].getAimGFFast(w) : circGF);
                            }
                        }
                    } else if (mover.stealthActive && stealthModel.hasData()) {
                        // Uncontaminated stealth-regime aiming: fast 8D model locks onto orbiting bots in R01, 15D model refines later!
                        double sgf15 = stealthModel.getAimGFFast(w);
                        double sgf8 = stealthFastModel.hasData() ? stealthFastModel.getAimGFFast(w) : sgf15;
                        boolean pickFast = stealthFastModel.hasData()
                                && (stealthTrainedWaves < 220 || stealthFastHitEma >= stealthModelHitEma + 0.02);
                        double sgf = pickFast ? sgf8 : sgf15;
                        pointGun(bot, w, sgf, false);
                        isShadowing = false;
                        lastChosenExpert = pickFast ? stealthFastModel.name : stealthModel.name;
                        if (ticksUntilFire <= 1) {
                            lastExpertPredGF[0] = sgf15;
                            lastExpertPredGF[1] = sgf8;
                        }
                    } else if (ticksUntilFire > 1) {
                        if (gs.cpuGuardLevel == 0 && ticksUntilFire == 2) {
                            double gf = firingModel.getAimGFFast(w);
                            pointGun(bot, w, gf, applyShieldNoise);
                        } else {
                            aimAtBearing(bot, circBearing, applyShieldNoise);
                        }
                        lastChosenExpert = firingModel.name;
                    } else if (gs.cpuGuardLevel >= 1) {
                        // Adaptive CPU Guard: query only the single top firing expert with capped k (zero skipped turns!)
                        double gf = firingModel.getAimGFFast(w);
                        pointGun(bot, w, gf, applyShieldNoise);
                        isShadowing = false;
                        lastChosenExpert = firingModel.name;
                    } else {
                        List<Double> gfs = new ArrayList<>();
                        boolean[] activeExp = new boolean[experts.length];
                        double activeWSum = 0.0;
                        if (gs.enemyIsAlive) {
                            gfs = firingModel.getAimGFs(w, ANGLES_TO_SCORE);
                            for (int k = 0; k < experts.length; k++) {
                                if (experts[k] == firingModel) {
                                    lastExpertPredGF[k] = gfs.get(0);
                                    activeExp[k] = true;
                                    activeWSum += moeWeights[k];
                                } else if (experts[k].hasData() && (moeWeights[k] >= 0.12 || moeRealObs < 12)) {
                                    double egf = experts[k].prepareEdges(w);
                                    lastExpertPredGF[k] = egf;
                                    gfs.add(egf);
                                    activeExp[k] = true;
                                    activeWSum += moeWeights[k];
                                } else if (experts[k].hasData()) {
                                    lastExpertPredGF[k] = experts[k].getAimGFFast(w);
                                } else {
                                    lastExpertPredGF[k] = Double.NaN;
                                }
                            }
                        } else {
                            gfs.add(0.0);
                            for (int i = 0; i < ANGLES_TO_SCORE - 1; i++) gfs.add(2.0 * Math.random() - 1.0);
                        }
                        double enHrNow = gs.enemyHitRate.getHitRate();
                        boolean allowShadowing = (enHrNow >= 0.015 && !mover.stealthActive && !antiEnemyShield);
                        if (allowShadowing) {
                            gfs.addAll(shadowScorer.getHelpfulShadowGFs(w));
                        }

                        List<Double> dangers = allowShadowing ? shadowScorer.getDangersAfterNewShadows(gfs, w) : null;
                        double maxD = 1e-6;
                        if (dangers != null) {
                            for (double dv : dangers) if (dv > maxD) maxD = dv;
                        }
                        double bodyTurn = gs.getMyState(1).heading - ms.heading;
                        double minGT = Utils.normalRelativeAngle(bodyTurn - Math.PI / 9.01);
                        double maxGT = Utils.normalRelativeAngle(bodyTurn + Math.PI / 9.01);
                        double bestSc = -1.0;
                        int bestIdx = 0;
                        double shExp = allowShadowing ? (2.0 * Math.pow(
                                (Math.max(0.001, enHrNow) / Math.max(0.001, gs.myHitRate.getHitRate()))
                                        * (Math.max(0.1, gs.lastEnemyBulletPower) / Math.max(0.1, bulletPower)), 0.25)) : 0.0;

                        boolean useMoEBlend = gs.enemyIsAlive && moeRealObs >= 8 && activeWSum > 1e-6;
                        double bestRawProb = 0.0;
                        for (int i = 0; i < gfs.size(); i++) {
                            double gf = gfs.get(i);
                            double aimSc;
                            if (!gs.enemyIsAlive) {
                                aimSc = (i == 0 ? 0.301 : 0.3);
                            } else if (useMoEBlend) {
                                // Peak-normalized Hedge probability pooling prevents spiky experts from hijacking smooth ones!
                                double s = 0.0;
                                for (int k = 0; k < experts.length; k++) {
                                    if (activeExp[k]) {
                                        s += (moeWeights[k] / activeWSum) * experts[k].scoreAimGFNorm(gf);
                                    }
                                }
                                aimSc = s;
                            } else {
                                aimSc = firingModel.scoreAimGF(gf);
                            }
                            double rawP = firingModel.scoreAimGF(gf);
                            if (rawP > bestRawProb) bestRawProb = rawP;
                            double sc = allowShadowing
                                    ? (aimSc / Math.max(1e-12, Math.pow(dangers.get(i), shExp)))
                                    : aimSc;
                            double gt = Utils.normalRelativeAngle(w.getBearing(gf) - bot.getGunHeadingRadians());
                            if (gt > minGT && gt < maxGT) sc *= 1.1;
                            if (sc > bestSc) {
                                bestSc = sc;
                                bestIdx = i;
                            }
                        }
                        if (gs.enemyIsAlive && firingModel.hasData()) {
                            lastBestAimProb = bestRawProb;
                            aimProbEma = 0.96 * aimProbEma + 0.04 * bestRawProb;
                        }
                        lastShadowRatio = (dangers != null && bestIdx < dangers.size()) ? (dangers.get(bestIdx) / maxD) : 1.0;
                        double chosenGF = gfs.get(bestIdx);
                        pointGun(bot, w, chosenGF, applyShieldNoise);
                        isShadowing = allowShadowing && Math.abs(chosenGF - gfs.get(0)) > 0.01;
                        lastChosenExpert = firingModel.name;
                    }
                } else {
                    if (mover.stealthActive && mover.stealthShots < 18 && mainModel.hasData()) {
                        firingModel = mainModel;
                    } else if (moeRealObs >= 8) {
                        DuelKnnAimModel bestM = mainModel;
                        double bestW = -1.0;
                        for (int k = 0; k < experts.length; k++) {
                            if (experts[k].hasData() && moeWeights[k] > bestW) {
                                bestW = moeWeights[k];
                                bestM = experts[k];
                            }
                        }
                        firingModel = bestM;
                    } else {
                        firingModel = (gs.myHitRate.hitRateInBounds(0.0, 0.12) && antiSurferModel.hasData())
                                ? antiSurferModel : mainModel;
                    }
                }
            }

            private double meleeWarmStartGF(AdvancedRobot bot, DuelWaveWithFeatures w) {
                double dH = Utils.normalRelativeAngle(w.enemyState.heading - w.prevEnemyState.heading);
                Rectangle2D.Double rect = new Rectangle2D.Double(
                        WALL_MARGIN, WALL_MARGIN, field.width - 2.0 * WALL_MARGIN, field.height - 2.0 * WALL_MARGIN);
                List<PifPoint> cloud = meleeFallbackPif.predictCloud(
                        bot.getRoundNum(), gs.gameTime + 1L, w.source.x, w.source.y, w.speed, rect,
                        w.enemyState.location.x, w.enemyState.location.y,
                        w.enemyState.heading, w.enemyState.velocity, dH);
                if (cloud.isEmpty()) return 0.0;
                double bestAng = w.absoluteBearing;
                double bestW = -1.0;
                int n = cloud.size();
                double[] angs = new double[n];
                double[] ws = new double[n];
                double[] hws = new double[n];
                for (int i = 0; i < n; i++) {
                    PifPoint pt = cloud.get(i);
                    double d = Math.max(36.0, Point2D.distance(w.source.x, w.source.y, pt.x, pt.y));
                    angs[i] = absoluteBearing(w.source.x, w.source.y, pt.x, pt.y);
                    ws[i] = pt.w;
                    hws[i] = Math.atan(18.0 / d);
                }
                for (int i = 0; i < n; i++) {
                    double cand = angs[i];
                    double sum = 0.0;
                    for (int j = 0; j < n; j++) {
                        if (Math.abs(Utils.normalRelativeAngle(angs[j] - cand)) <= hws[j]) {
                            sum += ws[j];
                        }
                    }
                    if (sum > bestW) {
                        bestW = sum;
                        bestAng = cand;
                    }
                }
                return w.getGF(Utils.normalRelativeAngle(bestAng - w.absoluteBearing));
            }

            private void aimAtBearing(AdvancedRobot bot, double bearing, boolean applyNoise) {
                lastAimBearing = applyNoise ? Utils.normalAbsoluteAngle(bearing + shieldAimNoiseRad) : bearing;
                bot.setTurnGunRightRadians(Utils.normalRelativeAngle(lastAimBearing - bot.getGunHeadingRadians()));
            }

            private void pointGun(AdvancedRobot bot, DuelWave w, double gf, boolean applyNoise) {
                aimAtBearing(bot, w.getBearing(gf), applyNoise);
            }

            void onBulletHit(BulletHitEvent e) {
                lastMyHitTime = e.getTime();
                if (stationaryStreak >= 2 || prevStationaryStreak >= 2) {
                    reactiveDodgeActive = true;
                }
                DuelAimWave hw = aimWaves.getHitWave(e.getBullet().getPower());
                if (hw != null) {
                    for (DuelAimWave w : aimWaves.waves) {
                        if (!w.hasBullet && Math.abs(w.fireTime - hw.fireTime) <= 3) {
                            w.didHit = true;
                        }
                    }
                }
            }

            void onBulletHitBullet(BulletHitBulletEvent e, AdvancedRobot bot) {
                if (!gs.enemyIsAlive) return;
                Bullet b = e.getBullet();
                DuelAimWave hw = aimWaves.getBulletHitBulletWave(new Point2D.Double(b.getX(), b.getY()), b.getPower(), bot.getTime());
                if (hw != null) {
                    if (!hw.wasShadowShot && !mover.stealthActive) {
                        roundShieldCollides++;
                        consecShieldCollides++;
                        consecCleanReal = 0;
                        shieldCollideEma = 0.72 * shieldCollideEma + 0.28;
                        lastShieldCollideTime = bot.getTime();
                        boolean wasShielding = enemyShielding;
                        if (consecShieldCollides >= (enemyShieldSuspected ? 2 : 3)
                                || (roundShieldCollides >= 4 && shieldCollideEma >= 0.42)) {
                            enemyShielding = true;
                        }
                        if (roundShieldCollides >= 4 && roundShieldCollides >= 0.40 * Math.max(1, roundRealFired)) {
                            enemyShieldSuspected = true;
                        }
                        if (!wasShielding && enemyShielding && gs.myState != null && gs.enemyState != null) {
                            shieldAimNoiseRad = sampleShieldNoise(gs.myState.distance(gs.enemyState));
                        }
                    }
                    for (DuelAimWave w : aimWaves.waves) {
                        if (!w.hasBullet && Math.abs(w.fireTime - hw.fireTime) <= 3) {
                            w.didCollide = true;
                        }
                    }
                }
            }

            void paint(Graphics2D g, AdvancedRobot bot) {
                DuelBotState es = gs.enemyState;
                if (es == null || !gs.enemyIsAlive) return;
                double dist = Point2D.distance(bot.getX(), bot.getY(), es.location.x, es.location.y);
                double ax = bot.getX() + Math.sin(lastAimBearing) * dist;
                double ay = bot.getY() + Math.cos(lastAimBearing) * dist;
                g.setColor(isShadowing ? new Color(0, 255, 120, 210) : new Color(0, 240, 255, 190));
                g.setStroke(new BasicStroke(1.6f));
                g.draw(new Line2D.Double(bot.getX(), bot.getY(), ax, ay));
                g.fill(new Ellipse2D.Double(ax - 4.5, ay - 4.5, 9, 9));

                g.setColor(new Color(255, 70, 150, 200));
                g.setStroke(new BasicStroke(1.4f));
                g.draw(new Rectangle2D.Double(es.location.x - 19, es.location.y - 19, 38, 38));

                // Draw live Sweep-Line GF probability density histogram in bottom-right
                DuelKnnAimModel.VisitEdge[] ed = firingModel.edges;
                if (ed != null && ed.length > 1) {
                    double bx = field.width - 220.0;
                    double by = 16.0;
                    g.setColor(new Color(12, 16, 30, 160));
                    g.fillRect((int) bx - 4, (int) by - 4, 208, 72);
                    g.setColor(new Color(255, 80, 130, 150));
                    for (int i = 1; i < ed.length; i++) {
                        double x0 = bx + (ed[i - 1].gf + 1.0) * 100.0;
                        double x1 = bx + (ed[i].gf + 1.0) * 100.0;
                        double hh = Math.min(64.0, ed[i - 1].prob * 120.0);
                        if (x1 > x0 && hh > 0.5) {
                            g.fill(new Rectangle2D.Double(x0, by, x1 - x0, hh));
                        }
                    }
                }
            }
        }

        static final class DuelMover {
            final DuelGameState gs;
            final DuelStrategy strategy;
            final DuelWaveManager wm;
            final DuelMoveWaves moveWaves;
            final DuelField field;
            final DuelDangerEstimator dangerEstimator;
            final DuelPathSurfer surfer;
            DuelMoveWave currentVirtualWave;
            // Dynamic Stealth Wall-Masked Surfer state (100% general counter to hard <13% HR Wave Surfers!)
            boolean stealthLocked = false;
            boolean stealthActive = false;
            boolean stealthFireNow = false;
            boolean stealthDisabled = false;
            boolean stealthBackingOff = false;
            boolean stealthUsedThisRound = false;
            boolean hadLongSurferRound = false;
            int roundStartMyShots = 0;
            int roundStartMyHits = 0;
            int roundStartEnShots = 0;
            int roundStartEnHits = 0;
            int stealthWallId = -1;
            int stealthSlideDir = 1;
            int stealthStallTicks = 0;
            int stealthDelayCount = 0;
            int stealthExtraSurf = 0;
            double stealthWallTarget = 28.0;
            double stealthObliqueAngle = 0.52;
            int stealthShots = 0;
            int stealthHits = 0;
            double stealthHitEma = 0.55;
            int stealthRoundsWon = 0;
            int stealthRoundsLost = 0;
            int stealthConsecLosses = 0;

            DuelMover(DuelStrategy strategy, DuelField field, DuelPaths paths) {
                this.strategy = strategy;
                this.gs = strategy.gs;
                this.wm = strategy.wm;
                this.moveWaves = wm.moveWaves;
                this.field = field;
                this.dangerEstimator = new DuelDangerEstimator(strategy, gs.enemyHitRate, field);
                this.surfer = new DuelPathSurfer(strategy, dangerEstimator, field, paths);
            }

            void onRoundStart() {
                surfer.clearState();
                currentVirtualWave = null;
                stealthActive = false;
                stealthFireNow = false;
                stealthBackingOff = false;
                stealthUsedThisRound = false;
                roundStartMyShots = gs.myHitRate.shotsPassed;
                roundStartMyHits = gs.myHitRate.hits;
                roundStartEnShots = gs.enemyHitRate.shotsPassed;
                roundStartEnHits = gs.enemyHitRate.hits;
                stealthWallId = -1;
                stealthSlideDir = (Math.random() < 0.5) ? 1 : -1;
                stealthStallTicks = 0;
                stealthDelayCount = 0;
                stealthExtraSurf = 0;
                stealthWallTarget = 24.0 + Math.random() * 20.0;
                stealthObliqueAngle = 0.44 + Math.random() * 0.24;
            }

            private void disableStealth() {
                stealthDisabled = true;
                stealthLocked = false;
                stealthActive = false;
                stealthFireNow = false;
                // Clear stealth-era hit rates so wall-hugging stats never pollute normal wave-surfing power selection!
                gs.myHitRate.clear();
                gs.enemyHitRate.clear();
                surfer.clearState();
            }

            void onRoundEnd(boolean won) {
                // Single-round long-surfer physics invariant: a non-stealth round needing >=65 shots at <18.5% HR
                // proves a true Wave Surfer (works even if DuelShielder ran in R0, and NEVER fires on non-surfers or sample bots!).
                int rMySh = (gs.myHitRate.shotsPassed >= roundStartMyShots)
                        ? (gs.myHitRate.shotsPassed - roundStartMyShots) : gs.myHitRate.shotsPassed;
                int rMyHt = (gs.myHitRate.hits >= roundStartMyHits)
                        ? (gs.myHitRate.hits - roundStartMyHits) : gs.myHitRate.hits;
                int rEnSh = (gs.enemyHitRate.shotsPassed >= roundStartEnShots)
                        ? (gs.enemyHitRate.shotsPassed - roundStartEnShots) : gs.enemyHitRate.shotsPassed;
                int rEnHt = (gs.enemyHitRate.hits >= roundStartEnHits)
                        ? (gs.enemyHitRate.hits - roundStartEnHits) : gs.enemyHitRate.hits;
                if (!stealthUsedThisRound && !strategy.antiHOT && rMySh >= 65 && rEnSh >= 45) {
                    double rMyHR = (double) rMyHt / Math.max(1, rMySh);
                    double rEnHR = (double) rEnHt / Math.max(1, rEnSh);
                    if (rMyHR < 0.185 && rEnHR >= 0.005 && rEnHR < 0.16) {
                        hadLongSurferRound = true;
                    }
                }
                // Universal win-rate profit guard: never keep stealth active if it loses rounds to heavy gunners/PM/style-switch bots!
                if (stealthUsedThisRound) {
                    if (won) {
                        stealthRoundsWon++;
                        stealthConsecLosses = 0;
                    } else {
                        stealthRoundsLost++;
                        stealthConsecLosses++;
                    }
                    int tot = stealthRoundsWon + stealthRoundsLost;
                    double shrNow = (stealthShots > 0) ? ((double) stealthHits / stealthShots) : 0.5;
                    if ((stealthRoundsLost >= 1 && stealthShots >= 10 && shrNow < 0.22)
                            || (stealthRoundsLost >= 3 && stealthRoundsWon == 0)
                            || (stealthRoundsWon >= 2 && stealthConsecLosses >= 3)
                            || (tot >= 5 && stealthRoundsLost > stealthRoundsWon)
                            || (tot >= 8 && ((double) stealthRoundsWon / tot) < 0.56)) {
                        disableStealth();
                    }
                }
            }

            void logStealthOutcome(boolean hit) {
                // Bail out fast if opponent surfs wall-masked shots (<17% by shot 12) OR recent stealth HR drops below 31% after R05!
                if (gs.roundNum >= 1) {
                    stealthShots++;
                    if (hit) stealthHits++;
                    stealthHitEma = 0.90 * stealthHitEma + 0.10 * (hit ? 1.0 : 0.0);
                    double shr = (double) stealthHits / stealthShots;
                    if ((stealthShots >= 12 && shr < 0.17)
                            || (stealthShots >= 50 && gs.roundNum >= 5 && stealthHitEma < 0.31 && shr < 0.40)) {
                        disableStealth();
                    }
                }
            }

            void move(AdvancedRobot bot) {
                if (gs.myState == null || gs.enemyState == null) return;
                if (gs.enemyFiredThisRound && gs.enemyHistory.size() >= 2 && gs.myHistory.size() >= 2) {
                    makeMovementWave();
                }
                for (DuelMoveWave w : moveWaves.update(gs.myState)) {
                    if (!w.didHit && !w.isVirtual && (w.hasBullet || w.didCollide)) {
                        gs.enemyHitRate.logShotPassed(w.power);
                    }
                    if (gs.enemyIsAlive) {
                        dangerEstimator.onVisit(w);
                    }
                }
                dangerEstimator.onTurn(gs, moveWaves);
                if (tryStealthWallSurf(bot)) return;
                stealthActive = false;
                stealthFireNow = false;
                surfer.surf(bot, strategy.ram ? Collections.emptyList() : moveWaves.getSurfableWaves());
            }

            /** Dynamic Stealth Wall-Masked Surfing:
             *  Activates ONLY against verified hard wave surfers after a confirmed long surfer round.
             *  Surfs laterally along a sweet-spot wall between shots to dodge enemy bullets, then accelerates
             *  from sub-2.0 into the wall on the exact firing tick with a 2.95-power bullet (combined wall +
             *  bullet energy drop > 3.0001 -> masks shot detection against standard energy-drop wave surfers). */
            private boolean tryStealthWallSurf(AdvancedRobot bot) {
                stealthFireNow = false;
                if (stealthDisabled || !gs.enemyIsAlive) return false;
                boolean trueRamNow = strategy.ram || (strategy.antiRam && strategy.ramScore.get() > 0.72
                        && gs.myState.distance(gs.enemyState) < 150.0);
                if (trueRamNow) return false;
                if (gs.myState.energy <= 3.50 || gs.enemyState.energy <= 0.1) return false;
                // Latch stealth cleanly on Tick 0 after any verified single-round long wave-surfer duel!
                if (!stealthLocked) {
                    if (!hadLongSurferRound || gs.roundNum < 1 || strategy.antiHOT) return false;
                    stealthLocked = true;
                }
                stealthActive = true;
                stealthUsedThisRound = true;

                DuelBotState ms = gs.myState;
                DuelBotState es = gs.enemyState;
                double mx = ms.location.x, my = ms.location.y;
                double ex = es.location.x, ey = es.location.y;
                double minX = 18.0, maxX = field.width - 18.0;
                double minY = 18.0, maxY = field.height - 18.0;

                // Pick fast-to-reach sweet-spot wall (~480-580px from enemy): starts firing by t~35 with crisp flight time!
                if (stealthWallId < 0 || ms.distance(es) < 245.0) {
                    double[] wDistToEn = new double[]{maxX - ex, ex - minX, maxY - ey, ey - minY};
                    double[] wDistToMe = new double[]{maxX - mx, mx - minX, maxY - my, my - minY};
                    int bestW = 0;
                    double bestSc = -1e9;
                    for (int i = 0; i < 4; i++) {
                        double enD = wDistToEn[i];
                        double sc = -Math.abs(enD - 540.0) - 0.55 * wDistToMe[i] + (enD < 300.0 ? -550.0 : 0.0);
                        if (sc > bestSc) { bestSc = sc; bestW = i; }
                    }
                    stealthWallId = bestW;
                }

                double outwardH, wallDist, alongPos, alongMin, alongMax;
                if (stealthWallId == 0) { // East
                    outwardH = Math.PI * 0.5; wallDist = maxX - mx; alongPos = my; alongMin = minY + 90.0; alongMax = maxY - 90.0;
                } else if (stealthWallId == 1) { // West
                    outwardH = Math.PI * 1.5; wallDist = mx - minX; alongPos = my; alongMin = minY + 90.0; alongMax = maxY - 90.0;
                } else if (stealthWallId == 2) { // North
                    outwardH = 0.0; wallDist = maxY - my; alongPos = mx; alongMin = minX + 90.0; alongMax = maxX - 90.0;
                } else { // South
                    outwardH = Math.PI; wallDist = my - minY; alongPos = mx; alongMin = minX + 90.0; alongMax = maxX - 90.0;
                }
                double tanH = Utils.normalAbsoluteAngle(outwardH + Math.PI * 0.5);
                int ticksUntilFire = (int) Math.ceil(ms.gunHeat / Math.max(0.01, field.gunCoolingRate));

                double cmdTurn = 0.0;
                int cmdDir = 1;
                double cmdMaxV = 8.0;

                // Brief dodge-delay ONLY if a bullet is literally <= 6 ticks away (keeps high ~21-tick fire cadence!)
                List<DuelMoveWave> sws = moveWaves.getSurfableWaves();
                boolean waveImminent = false;
                if (!sws.isEmpty() && stealthDelayCount < 4) {
                    DuelMoveWave w0 = sws.get(0);
                    double remDist = w0.source.distance(ms.location) - w0.radius;
                    if (remDist > 0.0 && remDist <= 6.0 * w0.speed) {
                        waveImminent = true;
                    }
                }
                boolean inSurfPhase = (ticksUntilFire > 4)
                        || (wallDist > 48.0)
                        || (stealthExtraSurf > 0 && ticksUntilFire <= 4 && stealthStallTicks < 8)
                        || (waveImminent && stealthStallTicks < 8);

                if (wallDist > 48.0) {
                    stealthBackingOff = false;
                    stealthStallTicks = 0;
                    // Surf while travelling quickly to the stealth wall
                    double desiredH = outwardH;
                    if (alongPos < alongMin) desiredH = Utils.normalAbsoluteAngle(outwardH - 0.40);
                    else if (alongPos > alongMax) desiredH = Utils.normalAbsoluteAngle(outwardH + 0.40);
                    if (!sws.isEmpty()) {
                        DuelMoveWave w0 = sws.get(0);
                        double aL = Utils.normalAbsoluteAngle(desiredH - 0.50);
                        double aR = Utils.normalAbsoluteAngle(desiredH + 0.50);
                        Point2D.Double pL = new Point2D.Double(clip(mx + Math.sin(aL) * 60.0, minX, maxX), clip(my + Math.cos(aL) * 60.0, minY, maxY));
                        Point2D.Double pR = new Point2D.Double(clip(mx + Math.sin(aR) * 60.0, minX, maxX), clip(my + Math.cos(aR) * 60.0, minY, maxY));
                        double dL = dangerEstimator.getApproximateDanger(w0, pL);
                        double dR = dangerEstimator.getApproximateDanger(w0, pR);
                        desiredH = (dL < dR) ? aL : aR;
                    }
                    double tf = Utils.normalRelativeAngle(desiredH - ms.heading);
                    double tb = Utils.normalRelativeAngle(desiredH + Math.PI - ms.heading);
                    if (Math.abs(tf) <= Math.abs(tb)) { cmdDir = 1; cmdTurn = tf; }
                    else { cmdDir = -1; cmdTurn = tb; }
                    cmdMaxV = 8.0;
                } else if (inSurfPhase) {
                    stealthBackingOff = false;
                    if (ticksUntilFire <= 4) {
                        if (stealthExtraSurf > 0) stealthExtraSurf--;
                        if (waveImminent) stealthDelayCount++;
                    } else {
                        stealthDelayCount = 0;
                        stealthStallTicks = 0;
                    }
                    // Phase 1: Crisp 2D Multi-Wave Surfing in compact 18..34px corridor (fast ~21-tick fire cadence + 2D dodging!)
                    boolean hitMinEnd = (alongPos < alongMin);
                    boolean hitMaxEnd = (alongPos > alongMax);
                    int forcedSlide = 0;
                    if (hitMinEnd) {
                        forcedSlide = (stealthWallId == 0 || stealthWallId == 3) ? -1 : 1;
                    } else if (hitMaxEnd) {
                        forcedSlide = (stealthWallId == 0 || stealthWallId == 3) ? 1 : -1;
                    }

                    int chosenDir = (forcedSlide != 0) ? forcedSlide : stealthSlideDir;
                    double chosenMaxV = 8.0;
                    double chosenDepth = stealthWallTarget;
                    if (forcedSlide == 0 && !sws.isEmpty()) {
                        int[] optDirs = (wallDist >= 12.0) ? new int[]{1, -1, 1, -1, 1, -1, 0} : new int[]{1, -1, 1, -1, 1, -1};
                        double[] optSpds = (wallDist >= 12.0) ? new double[]{8.0, 8.0, 8.0, 8.0, 4.5, 4.5, 0.0} : new double[]{8.0, 8.0, 8.0, 8.0, 4.5, 4.5};
                        double[] optDepths = (wallDist >= 12.0) ? new double[]{18.0, 18.0, 34.0, 34.0, 24.0, 24.0, wallDist} : new double[]{18.0, 18.0, 34.0, 34.0, 24.0, 24.0};
                        double bestDanger = Double.POSITIVE_INFINITY;
                        int waveLim = Math.min(2, sws.size());
                        for (int oi = 0; oi < optDirs.length; oi++) {
                            int opt = optDirs[oi];
                            double spdCap = optSpds[oi];
                            double depTgt = optDepths[oi];
                            double optH = (opt >= 0) ? tanH : Utils.normalAbsoluteAngle(tanH + Math.PI);
                            double optPull = (opt == 0) ? 0.0 : clip((depTgt - wallDist) * 0.032, -0.32, 0.72);
                            double simDesH = Utils.normalAbsoluteAngle(optH + (opt > 0 ? optPull : -optPull));
                            DuelPredictState ps = ms.asPredictState();
                            double totalDanger = 0.0;
                            boolean[] scored = new boolean[waveLim];
                            for (int step = 1; step <= 14; step++) {
                                double stf = Utils.normalRelativeAngle(simDesH - ps.heading);
                                double stb = Utils.normalRelativeAngle(simDesH + Math.PI - ps.heading);
                                int sDir = (opt == 0) ? 0 : ((Math.abs(stf) <= Math.abs(stb)) ? 1 : -1);
                                double sTurn = (opt == 0) ? 0.0 : ((sDir == 1) ? stf : stb);
                                double nh = Utils.normalAbsoluteAngle(ps.heading + DuelPhysics.turnIncrement(sTurn, ps.velocity));
                                double nv = clip(DuelPhysics.nextVelocity(ps.velocity, sDir), -spdCap, spdCap);
                                Point2D.Double nl = new Point2D.Double(
                                        clip(ps.location.x + Math.sin(nh) * nv, minX, maxX),
                                        clip(ps.location.y + Math.cos(nh) * nv, minY, maxY));
                                ps = new DuelPredictState(nl, nh, nv, ps.gameTime + 1L);
                                for (int wi = 0; wi < waveLim; wi++) {
                                    if (!scored[wi]) {
                                        DuelMoveWave ww = sws.get(wi);
                                        if (ww.radius + step * ww.speed >= ww.source.distance(nl) - 10.0) {
                                            double wMul = (wi == 0) ? 1.0 : 0.45;
                                            totalDanger += wMul * dangerEstimator.getApproximateDanger(ww, nl);
                                            scored[wi] = true;
                                        }
                                    }
                                }
                                if (scored[0] && (waveLim < 2 || scored[1])) break;
                            }
                            for (int wi = 0; wi < waveLim; wi++) {
                                if (!scored[wi]) {
                                    double wMul = (wi == 0) ? 1.0 : 0.45;
                                    totalDanger += wMul * dangerEstimator.getApproximateDanger(sws.get(wi), ps.location);
                                }
                            }
                            if (opt == stealthSlideDir && spdCap > 6.0) totalDanger *= 0.94;
                            if (opt == 0) totalDanger *= 1.15;
                            else if (spdCap < 6.0) totalDanger *= 1.05;
                            if (totalDanger < bestDanger) {
                                bestDanger = totalDanger;
                                chosenDir = opt;
                                chosenMaxV = spdCap;
                                chosenDepth = depTgt;
                            }
                        }
                    }

                    if (chosenDir == 0) {
                        cmdDir = 0;
                        cmdTurn = 0.0;
                        cmdMaxV = 0.0;
                    } else {
                        stealthSlideDir = chosenDir;
                        double slideH = (stealthSlideDir > 0) ? tanH : Utils.normalAbsoluteAngle(tanH + Math.PI);
                        double outPull = clip((chosenDepth - wallDist) * 0.032, -0.32, 0.72);
                        double desiredH = Utils.normalAbsoluteAngle(slideH + (stealthSlideDir > 0 ? outPull : -outPull));
                        double tf = Utils.normalRelativeAngle(desiredH - ms.heading);
                        double tb = Utils.normalRelativeAngle(desiredH + Math.PI - ms.heading);
                        if (Math.abs(tf) <= Math.abs(tb)) { cmdDir = 1; cmdTurn = tf; }
                        else { cmdDir = -1; cmdTurn = tb; }
                        double moveCosOut = Math.cos((cmdDir == 1 ? ms.heading : ms.heading + Math.PI) - outwardH);
                        if (wallDist < 6.0 && moveCosOut > 0.12) {
                            cmdDir = -cmdDir;
                            chosenMaxV = 8.0;
                        }
                        cmdMaxV = chosenMaxV;
                    }
                } else {
                    // Phase 2: Fast 20-Tick Cadence Sub-2.0 Accelerating Wall-Clip (1.96 -> 2.96 + 2.95 bullet = 3.43 >> 3.01!)
                    if (ticksUntilFire == 0) stealthStallTicks++;
                    if (stealthStallTicks == 14) {
                        stealthBackingOff = false;
                        stealthSlideDir = -stealthSlideDir;
                    }
                    double effAngle = (stealthStallTicks >= 20) ? 0.0 : stealthObliqueAngle;
                    if (alongPos < alongMin - 35.0) {
                        stealthSlideDir = (stealthWallId == 0 || stealthWallId == 3) ? -1 : 1;
                    } else if (alongPos > alongMax + 35.0) {
                        stealthSlideDir = (stealthWallId == 0 || stealthWallId == 3) ? 1 : -1;
                    }
                    double obliqueH = Utils.normalAbsoluteAngle(outwardH + (stealthSlideDir > 0 ? effAngle : -effAngle));
                    double tf = Utils.normalRelativeAngle(obliqueH - ms.heading);
                    double tb = Utils.normalRelativeAngle(obliqueH + Math.PI - ms.heading);
                    int driveDir = (Math.abs(tf) <= Math.abs(tb)) ? 1 : -1;
                    cmdTurn = (driveDir == 1) ? tf : tb;
                    double cosInto = Math.cos((driveDir == 1 ? ms.heading : ms.heading + Math.PI) - outwardH);
                    boolean headingIntoWall = (cosInto > 0.55);

                    double curV = ms.velocity;
                    double intoSpeed = curV * driveDir;
                    double accelMaxV = Math.min(3.0, Math.abs(curV) + 1.0);
                    double predTurn = DuelPhysics.turnIncrement(cmdTurn, curV);
                    double predH = Utils.normalAbsoluteAngle(ms.heading + predTurn);
                    double rawNextV = DuelPhysics.nextVelocity(curV, driveDir);
                    double predV = clip(rawNextV, -accelMaxV, accelMaxV);
                    double predX = mx + Math.sin(predH) * predV;
                    double predY = my + Math.cos(predH) * predV;
                    boolean willHitWallStrict = (predX < minX - 0.25 || predX > maxX + 0.25 || predY < minY - 0.25 || predY > maxY + 0.25);
                    double curNextV = clip(rawNextV, -Math.max(1.96, Math.abs(curV)), Math.max(1.96, Math.abs(curV)));
                    double cx = mx + Math.sin(predH) * curNextV;
                    double cy = my + Math.cos(predH) * curNextV;
                    boolean willHitCruise = (cx < minX + 0.05 || cx > maxX - 0.05 || cy < minY + 0.05 || cy > maxY - 0.05);
                    boolean gunAligned = Math.abs(bot.getGunTurnRemainingRadians()) < (stealthStallTicks >= 8 ? 0.035 : 0.015);
                    boolean subTwoWindow = (intoSpeed >= 1.75 && Math.abs(curV) <= 1.99);
                    boolean accelImpact = headingIntoWall && willHitWallStrict
                            && subTwoWindow
                            && Math.abs(predV) >= 2.75
                            && (Math.abs(predV) > Math.abs(curV) + 0.45);

                    if (wallDist >= 8.5) stealthBackingOff = false;

                    if (accelImpact && ms.gunHeat <= 0.0 && gunAligned) {
                        cmdDir = driveDir;
                        cmdMaxV = accelMaxV;
                        stealthFireNow = true;
                        stealthBackingOff = false;
                        stealthStallTicks = 0;
                        stealthDelayCount = 0;
                        stealthWallTarget = 18.0 + Math.random() * 16.0;
                        stealthObliqueAngle = 0.36 + Math.random() * 0.24;
                        stealthExtraSurf = (int) (Math.random() * 3.0);
                    } else if (stealthBackingOff) {
                        cmdDir = -driveDir;
                        cmdMaxV = 6.0;
                    } else if (!headingIntoWall) {
                        cmdDir = (wallDist < 9.5) ? -driveDir : driveDir;
                        cmdMaxV = 5.5;
                    } else if (wallDist < 4.2 && intoSpeed < 1.75) {
                        stealthBackingOff = true;
                        cmdDir = -driveDir;
                        cmdMaxV = 6.0;
                    } else if (willHitCruise && (ms.gunHeat > 0.0 || !gunAligned || !subTwoWindow)) {
                        stealthBackingOff = true;
                        cmdDir = -driveDir;
                        cmdMaxV = 5.0;
                    } else if (wallDist > 4.2) {
                        // Exact kinematic braking curve (v^2 - 1.96^2 = 2*a*d) arrives at wallDist ~ 2px at v = 1.96 with ZERO back-off!
                        cmdDir = driveDir;
                        cmdMaxV = clip(Math.sqrt(Math.max(0.0, (wallDist - 4.2) * 3.5) + 3.84), 1.96, 8.0);
                    } else {
                        cmdDir = driveDir;
                        cmdMaxV = 1.96;
                    }
                }

                // Populate exact sub-pixel gs.myFutureStates so DuelAimer's T+1 gun lead is exact!
                List<DuelBotState> fut = new ArrayList<>(4);
                DuelPredictState st = ms.asPredictState();
                for (int i = 0; i < 4; i++) {
                    double tStep = (i == 0) ? cmdTurn : 0.0;
                    double th = Utils.normalAbsoluteAngle(st.heading + DuelPhysics.turnIncrement(tStep, st.velocity));
                    double tv = clip(DuelPhysics.nextVelocity(st.velocity, cmdDir), -cmdMaxV, cmdMaxV);
                    Point2D.Double nl = new Point2D.Double(st.location.x + Math.sin(th) * tv, st.location.y + Math.cos(th) * tv);
                    st = field.wallCollisionCheck(new DuelPredictState(nl, th, tv, st.gameTime + 1L));
                    fut.add(new DuelBotState(st, ms));
                }
                gs.setMyFutureStates(fut);
                surfer.clearState();
                bot.setTurnRightRadians(cmdTurn);
                bot.setAhead(cmdDir * 100.0);
                bot.setMaxVelocity(cmdMaxV);
                return true;
            }

            private void makeMovementWave() {
                DuelMoveWave w = new DuelMoveWave(field, moveWaves,
                        gs.enemyHistory.subList(1, gs.enemyHistory.size()),
                        gs.myHistory.subList(1, gs.myHistory.size()),
                        Math.max(0.1, gs.lastEnemyBulletPower),
                        gs.enemyFiredLastTick, false, false);
                moveWaves.add(w);
                if (w.hasBullet) {
                    wm.onEnemyFire(w);
                    if (currentVirtualWave != null) {
                        moveWaves.remove(currentVirtualWave);
                        currentVirtualWave = null;
                    }
                }
                double lastEnE = gs.getEnemyState(-1).energy;
                if (lastEnE <= 0.0) return;

                List<DuelBotState> myWS = new ArrayList<>(gs.myHistory);
                List<DuelBotState> enWS = new ArrayList<>(gs.enemyHistory);
                double predP = clip(Math.min(gs.lastEnemyBulletPower, lastEnE), 0.1, 3.0);
                for (int i = 0; i < 2; i++) {
                    DuelBotState fe = gs.getEnemyState(i);
                    if (fe != null && fe.gunHeat < 1e-4) {
                        DuelMoveWave vw = new DuelMoveWave(field, moveWaves, enWS, myWS, predP, true, true, false);
                        if (currentVirtualWave != null) moveWaves.remove(currentVirtualWave);
                        moveWaves.add(vw);
                        currentVirtualWave = vw;
                        wm.onEnemyFire(vw);
                        break;
                    }
                    myWS.add(0, gs.getMyState(i));
                    enWS.add(0, gs.getEnemyState(i));
                }
            }

            void onHitByBullet(HitByBulletEvent e, AdvancedRobot bot) {
                DuelMoveWave hw = moveWaves.getHitWave(e.getPower());
                if (hw == null) {
                    if (bot.getTime() - gs.lastAmbiguousWallHitTime < 120) {
                        gs.wallMaskingDetected = true;
                    }
                    double bSpd = DuelPhysics.bulletSpeed(e.getPower());
                    DuelMoveWave bestW = null;
                    double bestErr = 2.5;
                    for (DuelMoveWave w : moveWaves.waves) {
                        if (w.isVirtual || w.hasBullet || w.didHit) continue;
                        double dist = w.source.distance(gs.myState.location);
                        double err = Math.abs((bot.getTime() - w.fireTime) - dist / bSpd);
                        if (err < bestErr) {
                            bestErr = err;
                            bestW = w;
                        }
                    }
                    if (bestW != null) {
                        bestW.didHit = true;
                        hw = bestW;
                    }
                }
                if (hw != null && hw.fireTime < bot.getTime() - 1) {
                    learnFromBullet(hw, e.getHeadingRadians(), bot);
                }
            }

            void onBulletHitBullet(BulletHitBulletEvent e, AdvancedRobot bot) {
                Bullet eb = e.getHitBullet();
                if (eb == null) return;
                DuelMoveWave hw = moveWaves.getBulletHitBulletWave(
                        new Point2D.Double(eb.getX(), eb.getY()), eb.getPower(), bot.getTime());
                if (hw == null && bot.getTime() - gs.lastAmbiguousWallHitTime < 120) {
                    gs.wallMaskingDetected = true;
                }
                if (hw != null) {
                    learnFromBullet(hw, eb.getHeadingRadians(), bot);
                }
            }

            private void learnFromBullet(DuelMoveWave w, double bulletHeading, AdvancedRobot bot) {
                w.hitOffset = Utils.normalRelativeAngle(bulletHeading - w.absoluteBearing);
                // Only turn off antiHOT when enemy demonstrates genuine led aiming (not random ±15° bhb collisions!).
                if ((w.didHit && Math.abs(w.hitGF()) > 0.12 && Math.abs(w.hitOffset) > 0.08)
                        || (w.didCollide && Math.abs(w.hitGF()) > 0.35 && Math.abs(w.hitOffset) > 0.32)) {
                    strategy.onNonHeadOnHit(bot);
                }
                dangerEstimator.onSeeBullet(w);
            }

            void paint(Graphics2D g, AdvancedRobot bot) {
                // Draw incoming 151-bin danger arcs + bullet shadow cutouts
                for (DuelMoveWave w : moveWaves.waves) {
                    if (!w.hasBullet || w.didHit || w.isSimulated || w.radius <= 4.0) continue;
                    double r = w.radius;
                    g.setColor(new Color(120, 180, 255, 50));
                    g.setStroke(new BasicStroke(1.0f));
                    g.draw(new Ellipse2D.Double(w.source.x - r, w.source.y - r, 2 * r, 2 * r));

                    double[] d = dangerEstimator.getDangers(w);
                    double maxD = 1e-6;
                    for (double v : d) if (v > maxD) maxD = v;
                    g.setStroke(new BasicStroke(3.0f));
                    for (int b = 0; b < DuelWave.BINS.nBins; b += 2) {
                        double norm = clip(d[b] / maxD, 0.0, 1.0);
                        boolean shadowed = (w.shadows != null && w.shadows[b] > 0.35);
                        if (shadowed) {
                            g.setColor(new Color(0, 230, 255, 195));
                        } else {
                            int red = (int) (255 * Math.min(1.0, norm * 2.0));
                            int grn = (int) (255 * Math.min(1.0, (1.0 - norm) * 2.0));
                            g.setColor(new Color(red, grn, 45, 185));
                        }
                        double a1 = w.getBearing(DuelWave.BINS.lowerGF[b]);
                        double a2 = w.getBearing(DuelWave.BINS.upperGF[Math.min(b + 1, DuelWave.BINS.nBins - 1)]);
                        g.draw(new Line2D.Double(
                                w.source.x + Math.sin(a1) * r, w.source.y + Math.cos(a1) * r,
                                w.source.x + Math.sin(a2) * r, w.source.y + Math.cos(a2) * r));
                    }
                }
                // Draw planned 3-wave PathSurfer path
                if (!surfer.currentPlan.isEmpty()) {
                    DuelSimulation s = surfer.currentPlan.get(surfer.currentPlan.size() - 1).s;
                    g.setStroke(new BasicStroke(2.2f));
                    for (int i = 1; i < s.states.size(); i++) {
                        int act = (i - 1 < s.path.size()) ? s.path.get(i - 1) : 0;
                        g.setColor(act == 0 ? Color.LIGHT_GRAY : (act == 1 ? new Color(0, 255, 190) : new Color(255, 110, 80)));
                        Point2D.Double p0 = s.states.get(i - 1).location;
                        Point2D.Double p1 = s.states.get(i).location;
                        g.draw(new Line2D.Double(p0.x, p0.y, p1.x, p1.y));
                    }
                    Point2D.Double e1 = surfer.currentPlan.get(0).s.getEndLocation();
                    g.setColor(new Color(255, 255, 255, 190));
                    g.setStroke(new BasicStroke(1.3f));
                    g.draw(new Rectangle2D.Double(e1.x - 18, e1.y - 18, 36, 36));
                }
            }
        }

        static final class DuelScanner {
            private static final double SCAN_WIDTH = Math.PI / 32.0;
            private static final int REVERSALS_BEFORE_SWEEP = 3;

            final DuelGameState gs;
            final DuelField field;
            int radarDir = 1;
            int reversals = 0;
            boolean hasScanned = false;

            DuelScanner(DuelGameState gs, DuelField field) {
                this.gs = gs;
                this.field = field;
            }

            void onRoundStart(AdvancedRobot bot) {
                hasScanned = false;
                reversals = 0;
                radarDir = nonzeroSign(DuelGeom.offset(
                        new Point2D.Double(bot.getX(), bot.getY()), field.center, bot.getRadarHeadingRadians()));
                bot.setTurnGunRightRadians(radarDir * Double.POSITIVE_INFINITY);
                bot.setTurnRadarRightRadians(radarDir * Double.POSITIVE_INFINITY);
            }

            void search(AdvancedRobot bot) {
                if (gs.myState != null && gs.enemyState != null && reversals < REVERSALS_BEFORE_SWEEP) {
                    int nd = nonzeroSign(gs.myState.offset(gs.enemyState, bot.getRadarHeadingRadians()));
                    if (nd != radarDir) {
                        radarDir = nd;
                        reversals++;
                    }
                }
                bot.setTurnRadarRightRadians(radarDir * Double.POSITIVE_INFINITY);
            }

            void scan(AdvancedRobot bot) {
                if (!hasScanned) {
                    bot.setTurnGunRightRadians(-radarDir * Math.PI / 10.0);
                    hasScanned = true;
                }
                reversals = 0;
                double rt = gs.myState.offset(gs.enemyState, bot.getRadarHeadingRadians());
                bot.setTurnRadarRightRadians(rt + nonzeroSign(rt) * SCAN_WIDTH);
            }
        }

        // ---------------------------------------------------------------------
        // ONLINE ADAPTIVE BULLET SHIELDER (ZERO HARDCODED BOT LIST!)
        // Automatically probes & locks onto deterministic/predictable 1v1 guns
        // while bailing after at most 2 unpredicted stationary hits vs top surfers.
        // ---------------------------------------------------------------------
        static final class DuelShielder {
            private static final int STATE_IDLE = 0;
            private static final int STATE_TRIAL = 1;
            private static final int STATE_LOCKED = 2;
            private static final int STATE_DISABLED = 3;

            private static final int POWERS = 10;
            private static final double WIGGLE_SIZE = 0.1;

            final DuelGameState gs;
            final DuelWaveManager wm;
            final DuelField field;
            final List<ShieldPlan> plans = new ArrayList<>();
            final List<BulletPredictor> predictors;

            int state = STATE_IDLE;
            int wiggleDirection = 1;
            int lastOrbitDirection = 1;
            boolean enemyHasMoved = false;

            int trialTicks = 0;
            int trialIntercepts = 0;
            int trialPostLearnHits = 0;
            int trialShotsPassed = 0;
            final ArrayDeque<long[]> trialPendingChecks = new ArrayDeque<>();
            long firstLearnedTime = -1L;
            long lastEnemyFireTime = 0L;
            double trialDamage = 0.0;
            double trialPostLearnDamage = 0.0;
            double totalShieldDamage = 0.0;
            int shieldRamHits = 0;
            int roundEnemyShots = 0;
            double lastPredHeading = Double.NaN;
            Point2D.Double lastPredSource = null;

            DuelShielder(DuelGameState gs, DuelWaveManager wm, DuelField field) {
                this.gs = gs;
                this.wm = wm;
                this.field = field;
                this.predictors = Arrays.asList(
                        new ApproxAbsBearingPredictor(),
                        new AbsBearingPredictor(),
                        new PrevAbsBearingPredictor(),
                        new NoAdjustPrevAbsBearingPredictor(),
                        new PrevAbsBearingWithDirectionalOffsetPredictor()
                );
            }

            void onRoundStart() {
                plans.clear();
                roundEnemyShots = 0;
                lastEnemyFireTime = 0L;
                lastPredHeading = Double.NaN;
                lastPredSource = null;
            }

            void disableForBattle() {
                state = STATE_DISABLED;
                plans.clear();
            }

            boolean isActive() {
                return state == STATE_TRIAL || state == STATE_LOCKED;
            }

            boolean stepControl(AdvancedRobot bot, DuelStrategy strategy, boolean midRoundEntry, DuelMover mover) {
                if (midRoundEntry || state == STATE_DISABLED || gs.wallMaskingCount >= 3
                        || gs.myState == null || gs.enemyState == null) {
                    if (state != STATE_DISABLED && gs.wallMaskingCount >= 3) {
                        state = STATE_DISABLED;
                        plans.clear();
                        mover.surfer.clearState();
                    }
                    return false;
                }
                double dist = gs.myState.distance(gs.enemyState);
                double advHeading = -Math.cos(gs.enemyState.heading - gs.myState.absoluteBearing(gs.enemyState));
                double advVel = gs.enemyState.velocity * advHeading;
                boolean chargingRam = strategy.antiRam || (advVel > 2.5 && dist < 320.0);

                if (state == STATE_IDLE) {
                    // Online zero-hardcoding probe from Round 0 tick 1 (skip against charging rammers!)
                    if (bot.getRoundNum() == 0
                            && gs.gameTime >= 1 && gs.gameTime <= 35
                            && gs.enemyIsAlive && gs.enemyState.energy > 15.0
                            && !chargingRam
                            && dist > 110.0) {
                        state = STATE_TRIAL;
                        plans.clear();
                        trialTicks = 0;
                        trialIntercepts = 0;
                        trialPostLearnHits = 0;
                        trialShotsPassed = 0;
                        trialPendingChecks.clear();
                        firstLearnedTime = -1L;
                        lastEnemyFireTime = gs.gameTime;
                        trialDamage = 0.0;
                        trialPostLearnDamage = 0.0;
                        mover.surfer.clearState();
                    } else {
                        return false;
                    }
                }

                // Detect conditional-fire / passive bots (e.g. Flick, BoulderZY) before inactivity damage kills us!
                // Never trigger when enemy is already energy-starved (<35 HP and >15 HP behind us — inactivity kills THEM!).
                boolean enemyStoppedFiring = gs.enemyIsAlive
                        && (gs.enemyState.energy > 35.0 || gs.enemyState.energy >= gs.myState.energy - 15.0)
                        && (gs.gameTime - lastEnemyFireTime) > 220L;
                boolean energyStarveFailing = gs.enemyIsAlive
                        && (gs.gameTime > 320 && gs.enemyState.energy > 91.0);
                // Early mid-air miss detector for EVERY trial bullet: if any shield bullet passes enemy bullet's
                // crossing tick without colliding, bail out 12+ ticks BEFORE impact so PathSurfer dodges for 0.0 damage!
                while (!trialPendingChecks.isEmpty() && trialIntercepts >= trialPendingChecks.peekFirst()[1]) {
                    trialPendingChecks.pollFirst();
                }
                boolean midAirInterceptMissed = (!trialPendingChecks.isEmpty()
                        && gs.gameTime >= trialPendingChecks.peekFirst()[0]);
                // Stationary bots (never moved by tick 26) are killed in 7 shots at 100% hit rate & 0% enemy hit rate!
                boolean stationaryTarget = (!enemyHasMoved && gs.gameTime > 26L);

                if (state == STATE_TRIAL) {
                    trialTicks++;
                    if (trialIntercepts >= 3 && trialDamage <= 0.0) {
                        state = STATE_LOCKED;
                    } else if (trialDamage > 0.0
                            || chargingRam
                            || stationaryTarget
                            || midAirInterceptMissed
                            || enemyStoppedFiring
                            || energyStarveFailing
                            || (trialShotsPassed >= 4 && trialIntercepts == 0)
                            || dist < 175.0
                            || (gs.lastEnemyBulletPower >= 2.9 && dist < 260.0)
                            || (trialTicks > 240 && trialIntercepts < 2)
                            || !gs.enemyIsAlive) {
                        state = STATE_DISABLED;
                        plans.clear();
                        mover.surfer.clearState();
                        gs.myHitRate.clear();
                        gs.enemyHitRate.clear();
                        return false;
                    }
                }

                if (state == STATE_LOCKED) {
                    if (totalShieldDamage > 145.0
                            || chargingRam
                            || stationaryTarget
                            || enemyStoppedFiring
                            || energyStarveFailing
                            || (gs.gameTime > 260 && roundEnemyShots == 0 && gs.enemyIsAlive)) {
                        state = STATE_DISABLED;
                        plans.clear();
                        mover.surfer.clearState();
                        gs.myHitRate.clear();
                        gs.enemyHitRate.clear();
                        return false;
                    }
                }

                return state == STATE_TRIAL || state == STATE_LOCKED;
            }

            void shield(AdvancedRobot bot) {
                DuelBotState myState = gs.myState;
                DuelBotState enemyState = gs.enemyState;
                if (Math.abs(enemyState.velocity) > 0.01) {
                    enemyHasMoved = true;
                }

                // Track exact lastOrbitDirection from T-2 (mirrors Shielder.java so directional-offset predictors work!)
                DuelBotState prevMy = gs.getMyState(-2);
                DuelBotState prevEn = gs.getEnemyState(-2);
                if (prevMy != null && prevEn != null && Math.abs(prevMy.velocity) > 1e-6) {
                    lastOrbitDirection = DuelGeom.orbitDir(prevEn.absoluteBearing(prevMy),
                            prevMy.heading, (int) Math.signum(prevMy.velocity));
                }

                if (gs.enemyFiredLastTick && gs.enemyHistory.size() >= 2 && gs.myHistory.size() >= 2) {
                    roundEnemyShots++;
                    lastEnemyFireTime = gs.gameTime;
                    DuelMoveWave w = new DuelMoveWave(field, wm.moveWaves,
                            gs.enemyHistory.subList(1, gs.enemyHistory.size()),
                            gs.myHistory.subList(1, gs.myHistory.size()),
                            Math.max(0.1, gs.lastEnemyBulletPower),
                            true, false, false);
                    w.shieldOrbitDir = lastOrbitDirection;
                    wm.moveWaves.add(w);

                    wiggleDirection *= -1;
                    long coolTicks = Math.max(1L, (long) Math.ceil(bot.getGunHeat() / field.gunCoolingRate));
                    double gunErr = Math.abs(Utils.normalRelativeAngle(
                            myState.absoluteBearing(enemyState) - bot.getGunHeadingRadians()));
                    long turnTicks = (long) Math.ceil(gunErr / Rules.GUN_TURN_RATE_RADIANS);
                    long earliestFire = gs.gameTime + Math.max(coolTicks, Math.max(1L, turnTicks));
                    double predHeading = getBestPredictor().predictBulletHeading(w);
                    lastPredHeading = predHeading;
                    lastPredSource = w.source;

                    // Classic battle-proven earliest-tick wiggle/no-wiggle shadow solver (locks 94-100% on GF/DC/PM shielders!)
                    ShieldPlan bestPlan = null;
                    for (int wi = 0; wi < 2; wi++) {
                        boolean wiggle = (wi == 0);
                        List<Double> pList = getPowers(bot, myState, w, earliestFire, wiggle, predHeading);
                        for (int pi = 0; pi < pList.size(); pi++) {
                            ShieldPlan cand = new ShieldPlan(bot, w, pList.get(pi), earliestFire, wiggle, predHeading);
                            if (bestPlan == null || cand.score > bestPlan.score) {
                                bestPlan = cand;
                            }
                        }
                    }
                    if (bestPlan != null) {
                        plans.add(bestPlan);
                        // Arm exact mid-air crossing tick check for EVERY trial shot so missed Shot #1/#2/#3 dodges BEFORE impact!
                        if (state == STATE_TRIAL) {
                            double d0 = w.source.distance(myState.location);
                            double mySpd = DuelPhysics.bulletSpeed(bestPlan.bulletPower);
                            long crossT = (long) Math.ceil(
                                    (d0 + w.fireTime * w.speed + bestPlan.fireTime * mySpd) / (w.speed + mySpd)) + 2L;
                            int expectedIntercepts = trialIntercepts + trialPendingChecks.size() + 1;
                            trialPendingChecks.addLast(new long[]{crossT, expectedIntercepts});
                        }
                    }
                }

                for (DuelMoveWave w : wm.moveWaves.update(myState)) {
                    if (!w.didHit && !w.isVirtual && (w.hasBullet || w.didCollide)) {
                        gs.enemyHitRate.logShotPassed(w.power);
                        if (state == STATE_TRIAL && !w.didCollide) {
                            trialShotsPassed++;
                        }
                    }
                }

                if (plans.isEmpty()) {
                    bot.setMaxVelocity(8.0);
                    bot.setAhead(0.0);
                    bot.setTurnRightRadians(Utils.normalRelativeAngle(
                            parallelHeading(bot, myState.absoluteBearing(enemyState)) - bot.getHeadingRadians()));
                    double gunTurn = myState.offset(enemyState, bot.getGunHeadingRadians());
                    bot.setTurnGunRightRadians(gunTurn);
                    // Finish a disabled (0.0 HP) opponent cleanly with a 0.1 bullet without moving!
                    if (gs.enemyIsAlive && enemyState.energy < 0.01 && bot.getGunHeat() == 0.0
                            && Math.abs(gunTurn) < 0.02 && myState.energy > 0.15) {
                        Bullet b = bot.setFireBullet(0.1);
                        if (b != null) gs.onFire(0.1);
                    }
                } else if (plans.get(0).execute(bot, gs.gameTime)) {
                    plans.remove(0);
                }
            }

            private double parallelHeading(AdvancedRobot bot, double absBearing) {
                return Math.sin(bot.getHeadingRadians() - absBearing) > 0.0
                        ? absBearing + Math.PI * 0.5
                        : absBearing - Math.PI * 0.5;
            }

            private List<Double> getPowers(AdvancedRobot bot, DuelBotState myState, DuelMoveWave targetWave,
                                           long fireTime, boolean wiggle, double predHeading) {
                List<Double> powers = new ArrayList<>(POWERS + 12);
                if (!enemyHasMoved) {
                    powers.add(0.1);
                    return powers;
                }
                double maxBase = Math.max(0.2, targetWave.power);
                double step = Math.pow(maxBase * 10.0, 1.0 / POWERS);
                double pCur = 0.1;
                for (int i = 0; i < POWERS; i++) {
                    powers.add(clip(pCur, 0.1, 3.0));
                    pCur *= step;
                }

                double heading = parallelHeading(bot, DuelGeom.absBearing(myState.location, targetWave.source));
                Point2D.Double fireLoc = wiggle
                        ? DuelGeom.project(myState.location, heading, wiggleDirection * WIGGLE_SIZE)
                        : myState.location;
                DuelBullet enemyBullet = new DuelBullet(targetWave, predHeading);
                Point2D.Double bPos = enemyBullet.getMidpoint(fireTime);
                double bDist = bPos.distance(fireLoc);
                double lastDist = Double.POSITIVE_INFINITY;
                long t = fireTime;
                int guard = 0;
                while (bDist < lastDist && guard++ < 90) {
                    lastDist = bDist;
                    t++;
                    bPos = enemyBullet.getMidpoint(t);
                    bDist = bPos.distance(fireLoc);
                    double neededSpeed = bDist / (t - fireTime + 0.5);
                    if (neededSpeed > 11.0 && neededSpeed < 19.7) {
                        double power = (20.0 - neededSpeed) / 3.0;
                        if (power >= 0.1 && power < targetWave.power) {
                            powers.add(power);
                        }
                    }
                }
                return powers;
            }

            void onHitByBullet(HitByBulletEvent e, AdvancedRobot bot) {
                double dmg = DuelPhysics.bulletDamage(e.getPower());
                totalShieldDamage += dmg;
                DuelMoveWave hw = wm.moveWaves.getHitWave(e.getPower());
                if (hw != null && hw.fireTime < bot.getTime() - 1) {
                    logBullet(hw, e.getHeadingRadians());
                }
                if (state == STATE_TRIAL) {
                    trialDamage += dmg;
                    // Stop bullet shielding immediately if hit during the start-of-match trial!
                    disableForBattle();
                }
            }

            void onBulletHitBullet(BulletHitBulletEvent e, AdvancedRobot bot) {
                Bullet eb = e.getHitBullet();
                if (eb == null) return;
                DuelMoveWave hw = wm.moveWaves.getBulletHitBulletWave(
                        new Point2D.Double(eb.getX(), eb.getY()), eb.getPower(), bot.getTime());
                if (hw != null) {
                    logBullet(hw, eb.getHeadingRadians());
                }
                if (state == STATE_TRIAL) {
                    if (firstLearnedTime < 0L) firstLearnedTime = 0L;
                    trialIntercepts++;
                    while (!trialPendingChecks.isEmpty() && trialIntercepts >= trialPendingChecks.peekFirst()[1]) {
                        trialPendingChecks.pollFirst();
                    }
                }
            }

            private void logBullet(DuelMoveWave w, double bulletHeading) {
                for (int i = 0; i < predictors.size(); i++) {
                    predictors.get(i).logBullet(w, bulletHeading);
                }
            }

            private BulletPredictor getBestPredictor() {
                BulletPredictor best = predictors.get(0);
                for (int i = 1; i < predictors.size(); i++) {
                    if (predictors.get(i).score > best.score) {
                        best = predictors.get(i);
                    }
                }
                return best;
            }

            void paint(Graphics2D g) {
                if (gs.myState == null) return;
                g.setColor(new Color(0, 235, 255, 160));
                g.setStroke(new BasicStroke(2.0f));
                g.draw(new Ellipse2D.Double(gs.myState.location.x - 28, gs.myState.location.y - 28, 56, 56));
                if (lastPredSource != null && !Double.isNaN(lastPredHeading)) {
                    Point2D.Double end = DuelGeom.project(lastPredSource, lastPredHeading, 550.0);
                    g.setColor(new Color(255, 220, 60, 150));
                    g.setStroke(new BasicStroke(1.2f));
                    g.draw(new Line2D.Double(lastPredSource.x, lastPredSource.y, end.x, end.y));
                }
            }

            final class ShieldPlan {
                final long fireTime;
                final double bulletPower;
                final double fireAngle;
                final double score;
                final double heading;
                final boolean wiggle;
                final int direction;

                ShieldPlan(AdvancedRobot bot, DuelMoveWave targetWave, double bulletPower,
                           long fireTime, boolean wiggle, double predHeading) {
                    this.fireTime = fireTime;
                    this.bulletPower = clip(bulletPower, 0.1, 3.0);
                    this.wiggle = wiggle;
                    this.direction = wiggleDirection;

                    this.heading = parallelHeading(bot, DuelGeom.absBearing(gs.myState.location, targetWave.source));
                    Point2D.Double fireLoc = wiggle
                            ? DuelGeom.project(gs.myState.location, heading, direction * WIGGLE_SIZE)
                            : gs.myState.location;
                    List<DuelBotState> myList = Collections.singletonList(
                            new DuelBotState(fireLoc, 0.0, 0.0, 0.0, 0.0, 0, 0, fireTime));
                    List<DuelBotState> enList;
                    if (gs.enemyFuture.size() >= 2) {
                        int off = Math.max(0, Math.min(gs.enemyFuture.size() - 2, (int) (fireTime - gs.gameTime)));
                        enList = gs.enemyFuture.subList(off, gs.enemyFuture.size());
                    } else {
                        enList = Arrays.asList(gs.enemyState, gs.enemyState);
                    }
                    DuelWave myWave = new DuelWave(field, myList, enList, this.bulletPower, false);
                    myWave.trackPreciseShadows = true;
                    DuelBullet enemyBullet = new DuelBullet(targetWave, predHeading);
                    myWave.addBulletShadows(enemyBullet);
                    DuelRange sh = myWave.shadow;
                    double width = (sh == null) ? 0.0 : Math.max(0.0, sh.end - sh.start);
                    this.fireAngle = myWave.absoluteBearing + (sh == null ? 0.0 : sh.middle());

                    double enDenom = Math.max(0.1, gs.enemyState.energy + targetWave.power);
                    double targetPower = targetWave.power * gs.myState.energy / enDenom;
                    double targetPowerCons = 0.9 * targetWave.power
                            * Math.max(0.1, gs.myState.energy - 1.0)
                            / Math.max(0.1, gs.enemyState.energy + targetWave.power - 1.0);
                    this.score = (sh == null ? 0.0 : 1.0)
                            + (width > 1e-6 ? 0.2 : 0.0)
                            + (width > 1e-5 ? 0.03 : 0.0)
                            + (!wiggle && width > 1e-4 ? 0.1 : 0.0)
                            + (this.bulletPower < targetPower ? 0.01 : 0.0)
                            + (this.bulletPower < targetPowerCons ? 0.01 : 0.0)
                            + width
                            - this.bulletPower * 1e-10;
                }

                boolean execute(AdvancedRobot bot, long gameTime) {
                    bot.setMaxVelocity(8.0);
                    bot.setTurnRightRadians(Utils.normalRelativeAngle(heading - bot.getHeadingRadians()));
                    bot.setTurnGunRightRadians(Utils.normalRelativeAngle(fireAngle - bot.getGunHeadingRadians()));
                    if (gameTime == fireTime - 1L && wiggle) {
                        bot.setAhead(direction * WIGGLE_SIZE);
                    } else if (gameTime == fireTime) {
                        if (gs.myState.energy > bulletPower + 0.01) {
                            Bullet fired = bot.setFireBullet(bulletPower);
                            if (fired != null) {
                                gs.onFire(bulletPower);
                            }
                        }
                        if (wiggle) {
                            bot.setAhead(-direction * WIGGLE_SIZE);
                        }
                    }
                    return gameTime >= fireTime;
                }
            }

            abstract static class BulletPredictor {
                final List<Double> hitOffsets = new ArrayList<>();
                double mostLikelyOffset = 0.0;
                double score = 0.0;

                BulletPredictor() {
                    setOffsetAndScore();
                }

                abstract double getBaseScore();
                abstract double getHeadOnBearing(DuelMoveWave w);

                double adjustOffset(double offset, DuelMoveWave w) {
                    return offset;
                }

                double predictBulletHeading(DuelMoveWave w) {
                    return getHeadOnBearing(w) + adjustOffset(mostLikelyOffset, w);
                }

                void logBullet(DuelMoveWave w, double bulletHeading) {
                    hitOffsets.add(adjustOffset(Utils.normalRelativeAngle(bulletHeading - getHeadOnBearing(w)), w));
                    if (hitOffsets.size() > 500) {
                        hitOffsets.remove(0);
                    }
                    setOffsetAndScore();
                }

                private double getOffsetScore(int idx, int histSize) {
                    double off = hitOffsets.get(idx);
                    double sc = (Math.abs(off) < 0.01 ? 2.0 : 0.0) - Math.abs(off) + idx * 1e-8;
                    int lim = Math.min(hitOffsets.size(), histSize);
                    for (int j = 0; j < lim; j++) {
                        if (idx != j && Math.abs(hitOffsets.get(j) - off) < 1e-5) {
                            sc += 1.0;
                        }
                    }
                    return sc;
                }

                private void setOffsetAndScore() {
                    double bestSc = -1e9;
                    int bestIdx = 0;
                    for (int i = 0; i < hitOffsets.size(); i++) {
                        double sc = getOffsetScore(i, 20);
                        if (sc > bestSc) {
                            bestSc = sc;
                            bestIdx = i;
                        }
                    }
                    mostLikelyOffset = hitOffsets.isEmpty() ? 0.0 : hitOffsets.get(bestIdx);
                    score = getBaseScore() + (hitOffsets.isEmpty() ? 0.0 : getOffsetScore(bestIdx, 1000));
                }
            }

            static final class PrevAbsBearingPredictor extends BulletPredictor {
                @Override double getHeadOnBearing(DuelMoveWave w) { return w.prevAbsoluteBearing; }
                @Override double getBaseScore() { return 5e-5; }
            }

            static final class NoAdjustPrevAbsBearingPredictor extends BulletPredictor {
                @Override double getHeadOnBearing(DuelMoveWave w) {
                    return w.prevAbsoluteBearing + w.fireState.heading - w.myState.heading;
                }
                @Override double getBaseScore() { return 4e-5; }
            }

            static final class ApproxAbsBearingPredictor extends BulletPredictor {
                @Override double getHeadOnBearing(DuelMoveWave w) {
                    return DuelGeom.absBearing(w.myState.getNextState(0.0).location, w.enemyState.location);
                }
                @Override double getBaseScore() { return 3e-5; }
            }

            static final class AbsBearingPredictor extends BulletPredictor {
                @Override double getHeadOnBearing(DuelMoveWave w) { return w.absoluteBearing; }
                @Override double getBaseScore() { return 2e-5; }
            }

            static final class PrevAbsBearingWithDirectionalOffsetPredictor extends BulletPredictor {
                @Override double getHeadOnBearing(DuelMoveWave w) { return w.prevAbsoluteBearing; }
                @Override double adjustOffset(double offset, DuelMoveWave w) {
                    int od = (w.shieldOrbitDir != 0) ? w.shieldOrbitDir : w.orbitDirection;
                    return offset * od;
                }
                @Override double getBaseScore() { return 1e-5; }
            }
        }
    }
}
