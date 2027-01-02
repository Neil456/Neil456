import Toybox.Graphics;
import Toybox.Lang;
import Toybox.System;
import Toybox.WatchUi;

class PanicLockView extends WatchUi.View {
    private var _status as String = "Press START";
    private var _detail as String = "";
    private var _color as ColorType = Graphics.COLOR_LT_GRAY;
    private var _count as Number = 0;

    function initialize() {
        View.initialize();
    }

    // Says "requested", never "locked": the watch has no proof of a lock.
    function showRequested() as Void {
        var t = System.getClockTime();
        _count++;
        _status = "Requested";
        // Number and time let hardware trials be matched against a video.
        _detail = Lang.format("#$1$  $2$:$3$:$4$", [
            _count, t.hour.format("%02d"), t.min.format("%02d"), t.sec.format("%02d")
        ]);
        _color = Graphics.COLOR_YELLOW;
        WatchUi.requestUpdate();
    }

    function showNotConnected() as Void {
        _status = "No phone";
        _detail = "Nothing sent";
        _color = Graphics.COLOR_RED;
        WatchUi.requestUpdate();
    }

    function onUpdate(dc as Dc) as Void {
        var x = dc.getWidth() / 2;
        var h = dc.getHeight();
        var center = Graphics.TEXT_JUSTIFY_CENTER | Graphics.TEXT_JUSTIFY_VCENTER;

        dc.setColor(Graphics.COLOR_WHITE, Graphics.COLOR_BLACK);
        dc.clear();
        dc.drawText(x, h * 30 / 100, Graphics.FONT_LARGE, "Lock iPhone", center);
        dc.setColor(_color, Graphics.COLOR_TRANSPARENT);
        dc.drawText(x, h * 52 / 100, Graphics.FONT_MEDIUM, _status, center);
        dc.drawText(x, h * 68 / 100, Graphics.FONT_SMALL, _detail, center);
    }
}
