package stelo;

import java.awt.geom.Rectangle2D;

import robocode.*;
import robocode.util.Utils;

public class EtudeNano extends AdvancedRobot {
	static double moveAmount = 120;
	static String log = "~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~";
	
	public void run() {
		setAdjustGunForRobotTurn(true);
		turnRadarRightRadians(Double.POSITIVE_INFINITY);
	}

	public void onScannedRobot(ScannedRobotEvent e) {
		String s;
		double absbearing;
		double heading;
		setTurnRightRadians(Math.cos(absbearing = e.getBearingRadians()));
		absbearing += heading = getHeadingRadians();
		setTurnRadarLeftRadians(getRadarTurnRemainingRadians());

		s = log = String.valueOf((char) Math.round(e.getVelocity() * Math.sin(e.getHeadingRadians() - absbearing))).concat(log);
		int len = 16;
		int t = (int) (e.getDistance() / 12.0);
		int idx;
		do {
			idx = s.indexOf(s.substring(0, --len), t);
		} while (idx < 0);
		do {
			absbearing += (short) s.charAt(--idx) / e.getDistance();
		} while (--t > 0);
		setTurnGunRightRadians(Utils.normalRelativeAngle(absbearing - getGunHeadingRadians()));
		setFire(3.0);
		setAhead(absbearing = moveAmount);

		if (Math.random() < 0.08 || !new Rectangle2D.Float(18, 18, 800-36, 600-36).contains(Math.sin(heading) * absbearing + getX(), Math.cos(heading) * absbearing + getY())) {
			moveAmount = -absbearing;
		}
	}
}
																																																						