#!/usr/bin/python3
"""One-time GNOME dock integration, applied in each user's own session."""
import fcntl
import json
import os
from pathlib import Path
import pwd
import subprocess
import sys

DESKTOP_ID = 'ai.polystrata.desktop.desktop'
LEGACY_DESKTOP_ID = 'polystrata.desktop'
MARKER = 'dock-integration-v2.json'


def pin_for_account(active_session=False):
    from gi.repository import Gio, GLib
    if active_session:
        bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        answer = bus.call_sync('org.freedesktop.DBus', '/org/freedesktop/DBus',
            'org.freedesktop.DBus', 'NameHasOwner', GLib.Variant('(s)', ('org.gnome.Shell',)),
            GLib.VariantType.new('(b)'), Gio.DBusCallFlags.NONE, 3000, None)
        if not answer.unpack()[0]:
            return
    schemas = Gio.SettingsSchemaSource.get_default()
    schema = schemas.lookup('org.gnome.shell', True) if schemas else None
    if schema is None:
        return
    state_home = Path(os.environ.get('XDG_STATE_HOME') or Path.home() / '.local/state')
    if not state_home.is_absolute():
        state_home = Path.home() / '.local/state'
    state = state_home / 'polystrata'
    state.mkdir(parents=True, exist_ok=True)
    with (state / '.dock-integration.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = state / MARKER
        if marker.exists():
            return
        settings = Gio.Settings.new_full(schema, None, None)
        favorites = list(settings.get_strv('favorite-apps'))
        target = []
        found = False
        for item in favorites:
            if item in (DESKTOP_ID, LEGACY_DESKTOP_ID):
                if not found:
                    target.append(DESKTOP_ID)
                    found = True
            else:
                target.append(item)
        # A previous integration followed by a manual unpin stays unpinned.
        if not found and not (state / 'dock-integration-v1.json').exists():
            target.append(DESKTOP_ID)
        if target != favorites:
            if not settings.is_writable('favorite-apps'):
                return
            if not settings.set_strv('favorite-apps', target):
                return
            Gio.Settings.sync()
            if list(settings.get_strv('favorite-apps')) != target:
                return
        marker.write_text(json.dumps({'schema': 2, 'desktop_id': DESKTOP_ID}) + '\n')
        print('PolyStrata dock integration completed.')


def integrate_logged_in_accounts():
    """dpkg runs as root; update favorites only through each live user's bus."""
    if os.geteuid() != 0:
        pin_for_account(active_session=True)
        return
    for runtime in sorted(Path('/run/user').glob('[0-9]*')):
        if not runtime.name.isdecimal() or not (runtime / 'bus').is_socket():
            continue
        uid = int(runtime.name)
        if uid == 0:
            continue
        try:
            account = pwd.getpwuid(uid)
            result = subprocess.run(['/usr/sbin/runuser', '-u', account.pw_name, '--',
                '/usr/bin/env', '-i', 'HOME=' + account.pw_dir,
                'USER=' + account.pw_name, 'LOGNAME=' + account.pw_name,
                'PATH=/usr/bin:/bin', 'XDG_RUNTIME_DIR=' + str(runtime),
                'DBUS_SESSION_BUS_ADDRESS=unix:path=' + str(runtime / 'bus'),
                '/usr/bin/python3', str(Path(__file__).resolve()), '--active-session'],
                timeout=15, capture_output=True, text=True)
            if result.returncode == 0 and result.stdout:
                print(result.stdout.strip())
        except (KeyError, OSError, subprocess.TimeoutExpired):
            # The login hook retries for users whose desktop is not ready yet.
            continue


if __name__ == '__main__':
    try:
        if '--install' in sys.argv[1:]:
            integrate_logged_in_accounts()
        else:
            pin_for_account(active_session='--active-session' in sys.argv[1:])
    except Exception as error:
        print('PolyStrata dock integration deferred: ' + str(error), file=sys.stderr)
        sys.exit(1)
