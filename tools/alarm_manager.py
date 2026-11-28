import logging
import re
from datetime import datetime
import voluptuous as vol

from homeassistant.core import HomeAssistant
from homeassistant.helpers import llm
import homeassistant.helpers.device_registry as dr
import homeassistant.helpers.area_registry as ar

from ..const import DOMAIN

_LOGGER = logging.getLogger(__name__)


class AlarmManagerTool(llm.Tool):
    """Tool to set and cancel alarms dynamically"""

    name = "alarm_manager"
    description = "Manage alarms. Set a new alarm, cancel existing ones, or check alarm status. Leave 'room' blank if unspecified."

    parameters = vol.Schema({
        vol.Required("action", description="Must be 'set', 'cancel', or 'status'."): vol.In(["set", "cancel", "status"]),
        vol.Optional("time", description="The timestamp requested for the alarm."): str,
        vol.Optional("room", description="The room containing the alarm."): str,
    })

    def _sanitize_time(self, time_str: str) -> str:
        """Deep cleans transcribed text to a strict HH:MM:00 format."""
        if not time_str:
            return ""

        clean = re.sub(r'([ap])\.?m\.?', r'\1m', time_str.lower().strip())

        if ":" not in clean:
            clean = re.sub(r'\b(\d{1,2})\s*(am|pm)\b', r'\1:00 \2', clean)
        if ":" not in clean:
            clean = re.sub(r'\b(\d{1,2})(\d{2})\b', r'\1:\2', clean)
        clean = re.sub(r'(\d+)[\.\s](\d+)', r'\1:\2', clean)

        for fmt in ("%I:%M %p", "%I:%M:%S %p", "%H:%M", "%H:%M:%S", "%I:%M"):
            try:
                return datetime.strptime(clean, fmt).strftime("%H:%M:00")
            except ValueError:
                continue
        return time_str

    async def async_call(self, hass: HomeAssistant, tool_input: llm.ToolInput, llm_context: llm.LLMContext) -> dict:
        action = tool_input.tool_args.get("action")
        raw_room = tool_input.tool_args.get("room", "").strip().lower()

        # Retrieve the central state tracker
        entries = hass.config_entries.async_entries(DOMAIN)
        if not entries:
            return {"error": "Integration not configured."}
        entry = entries[0]
        alarm_system = hass.data.get(DOMAIN, {}).get(entry.entry_id, {}).get("alarm_system")
        if not alarm_system:
            return {"error": "Alarm system is not initialized."}

        # Resolve Room targeting dynamically
        area_reg = ar.async_get(hass)
        valid_rooms = [area.name.lower().strip() for area in area_reg.async_list_areas()]
        target_room = raw_room if raw_room in valid_rooms else None

        if not target_room and llm_context.device_id:
            dev_reg = dr.async_get(hass)
            device = dev_reg.async_get(llm_context.device_id)
            if device and device.area_id:
                area = area_reg.async_get_area(device.area_id)
                if area:
                    target_room = area.name.lower().strip()

        if not target_room:
            target_room = "bedroom"  # Ultimate safety fallback

        # ----------------------------------------------------
        # ACTION: SET
        # ----------------------------------------------------
        if action == "set":
            raw_time = tool_input.tool_args.get("time")
            if not raw_time:
                return {"error": "Time is required."}

            clean_time = self._sanitize_time(raw_time)

            # Persist directly to AlarmSystem's Store without triggering an integration reload
            await alarm_system.async_update_room(
                target_room,
                {"time": clean_time, "enabled": True},
            )

            # Anti-Hallucination Formatting
            time_obj = datetime.strptime(clean_time, "%H:%M:%S")
            hour = time_obj.hour
            minute = time_obj.minute
            am_pm = "PM" if hour >= 12 else "AM"
            display_hour = hour % 12 or 12  # Converts 0 to 12 for midnight/noon

            if minute == 0:
                friendly_time = f"{display_hour} {am_pm}"
            else:
                friendly_time = f"{display_hour}:{minute:02d} {am_pm}"

            return {"result": f"Successfully set and enabled {target_room} alarm for {friendly_time}."}

        # ----------------------------------------------------
        # ACTION: CANCEL
        # ----------------------------------------------------
        elif action == "cancel":
            active_player = alarm_system.active_alarms.get(target_room)

            # If an alarm is actively ringing, SILENCE it only
            if active_player:
                try:
                    await hass.services.async_call("media_player", "media_stop", {"entity_id": active_player}, blocking=True)
                    # Restore the original volume
                    await alarm_system.async_restore_volume(active_player)
                    # Clean up the zombie state
                    del alarm_system.active_alarms[target_room]

                    # --- TV TURN-OFF LOGIC ---
                    wake_entity = alarm_system.alarms_config.get(target_room, {}).get("wake_entity")
                    is_tv = False

                    # Check if the active player itself is categorized as a TV
                    player_state = hass.states.get(active_player)
                    if player_state and player_state.attributes.get("device_class") == "tv":
                        is_tv = True

                    # Check if the configured wake_entity (e.g. Proxy) is a TV
                    if wake_entity and not is_tv:
                        wake_state = hass.states.get(wake_entity)
                        if wake_state and wake_state.attributes.get("device_class") == "tv":
                            is_tv = True

                    # Power down the TV
                    if is_tv:
                        # Prioritize the wake_entity (proxy) so custom shut-down scripts are respected
                        target_off = wake_entity if wake_entity else active_player
                        _LOGGER.info(f"⏰ ALARM MANAGER: Active alarm device is a TV. Turning off {target_off}.")

                        try:
                            # Use the universal 'homeassistant.turn_off' service to safely turn off any entity domain
                            await hass.services.async_call("homeassistant", "turn_off", {"entity_id": target_off})
                        except Exception as tv_err:
                            _LOGGER.warning(f"⚠️ ALARM MANAGER: Failed to turn off TV: {tv_err}")

                    return {"result": f"Successfully silenced the alarm in the {target_room}."}
                except Exception as e:
                    return {"error": f"Failed to stop media player: {e}"}

            # If no alarm is ringing, DISABLE the schedule for tomorrow
            else:
                await alarm_system.async_update_room(target_room, {"enabled": False})
                return {"result": f"Successfully disabled the scheduled alarm for the {target_room}.  Inform the user that this disabled the alarm for tomorrow."}

        # ----------------------------------------------------
        # ACTION: STATUS
        # ----------------------------------------------------
        elif action == "status":
            room_config = alarm_system.alarms_config.get(target_room, {})

            is_enabled = room_config.get("enabled", False)
            raw_alarm_time = room_config.get("time", "Not set")
            song = room_config.get("song", "Not set")
            media_player = room_config.get("media_player", "Not set")

            # Anti-Hallucination Formatting
            friendly_time = raw_alarm_time
            if raw_alarm_time != "Not set":
                try:
                    time_obj = datetime.strptime(raw_alarm_time, "%H:%M:%S")
                    hour = time_obj.hour
                    minute = time_obj.minute
                    am_pm = "PM" if hour >= 12 else "AM"
                    display_hour = hour % 12 or 12

                    if minute == 0:
                        friendly_time = f"{display_hour} {am_pm}"
                    else:
                        friendly_time = f"{display_hour}:{minute:02d} {am_pm}"
                except ValueError:
                    pass

            # Format a clean string for the LLM to read
            status_message = (
                f"Current Alarm Status for {target_room}:\n"
                f"- Enabled: {is_enabled}\n"
                f"- Time: {friendly_time}\n"
                f"- Song: {song}\n"
                f"- Target Device: {media_player}"
            )

            return {"result": status_message}