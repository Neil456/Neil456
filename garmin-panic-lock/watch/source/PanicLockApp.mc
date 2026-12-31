import Toybox.Application;
import Toybox.Lang;
import Toybox.WatchUi;

class PanicLockApp extends Application.AppBase {
    function initialize() {
        AppBase.initialize();
    }

    function getInitialView() as [Views] or [Views, InputDelegates] {
        var view = new PanicLockView();
        return [view, new PanicLockDelegate(view)];
    }
}
