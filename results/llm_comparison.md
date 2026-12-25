| backend | answer score | grounded | median latency |
|---|---|---|---|
| offline | 1.00 | 100% | 0.0 s |
| ollama:qwen2.5:7b | 0.98 | 100% | 11.3 s |

### offline

**Q: What objects were in the video?** (score 1.0, 0.0 s, tools: list_entities)

> Confirmed entities (seen in 2+ frames): 6 vehicle, 6 person, 2 animal, 1 package, 1 hazard
> - veh-001 White Tesla Model 3: 2 visit(s), 06:02-05:32, last at parking lot (known)
> - ani-002 Brown dog: 2 visit(s), 07:01-20:06, last at front lawn
> - veh-002 Blue Ford F150: 2 visit(s), 08:01-18:31, last at main gate
> - per-005 Person in green overalls: 1 visit(s), 09:01-12:06, last at front lawn (known)
> - veh-003 White Maruti Eeco: 1 visit(s), 11:00-11:04, last at driveway
> - per-009 Person in brown uniform: 1 visit(s), 11:01-11:02, last at garage
> - pkg-001 Brown package: 1 visit(s), 11:02-13:32, last at garage
> - veh-004 Red Honda City: 1 visit(s), 13:00-13:34, last at driveway
> - per-014 Person in white shirt: 1 visit(s), 13:05-13:34, last at backyard
> - veh-005 Grey Hyundai Creta: 1 visit(s), 14:30-14:31, last at main gate (WATCHLIST)
> - haz-001 Grey smoke: 1 visit(s), 16:02-16:03, last at warehouse
> - per-019 Person in security uniform: 1 visit(s), 22:00-05:31, last at main gate (known)
> - per-020 Person in dark hoodie: 1 visit(s), 23:56-00:06, last at main gate
> - ani-036 Bird: 1 visit(s), 23:57-00:06, last at main gate
> - per-021 Person in black jacket: 1 visit(s), 02:33-03:03, last at east fence
> - veh-010 Black Mahindra Scorpio: 1 visit(s), 03:30-03:31, last at main gate

**Q: How many times did the blue Ford F150 enter today?** (score 1.0, 0.0 s, tools: entity_profile)

> The Blue Ford F150 (veh-002) came onto the property 2 time(s): 08:01, 17:30.

**Q: When was the second time?** (score 1.0, 0.0 s, tools: entity_profile)

> Visit 2 of the Blue Ford F150: arrived 17:30, last seen 18:31, route main gate -> garage -> main gate (33 frames).

**Q: Was there any after-hours activity at the main gate?** (score 1.0, 0.01 s, tools: search_footage)

> [interpreted as sightings: zone=main_gate, start=22:00, end=06:00]
> 16 sighting(s) of 6 distinct entity(ies) (Each line is one patrol pass that saw the entity. Passes are not visits or entries: use entity_profile to count visits.)
> 22:00  Person in security uniform (guard) at main gate [standing] (13 frames, e.g. #2817)
> 22:30  Person in security uniform (guard) at main gate [standing] (11 frames, e.g. #2905)
> 23:54  Cat at main gate [standing] (1 frames, e.g. #3233)
> 23:56-00:06  Person in dark hoodie at main gate [standing, loitering] (146 frames, e.g. #3256)
> 23:57-00:06  Bird at main gate (2 frames, e.g. #3284)
> 01:00  Person in security uniform (guard) at main gate [standing] (11 frames, e.g. #3560)
> 01:30  Person in security uniform (guard) at main gate [standing] (13 frames, e.g. #3648)
> 02:00  Person in security uniform (guard) at main gate [standing] (13 frames, e.g. #3736)
> 02:30  Person in security uniform (guard) at main gate [standing] (9 frames, e.g. #3825)
> 03:00  Person in security uniform (guard) at main gate [standing] (12 frames, e.g. #3913)
> 03:30  Person in security uniform (guard) at main gate [standing] (13 frames, e.g. #4000)
> 03:30  Black Mahindra Scorpio (suv) at main gate [parked] (12 frames, e.g. #4000)
> 04:30  Person in security uniform (guard) at main gate [standing] (13 frames, e.g. #4176)
> 04:30  Bird at main gate (1 frames, e.g. #4177)
> 05:00  Person in security uniform (guard) at main gate [standing] (12 frames, e.g. #4264)
> ... 1 more

**Q: What happened at the warehouse in the afternoon?** (score 1.0, 0.01 s, tools: summary)

> Over 24 hours and 48 patrol sorties the drone logged 6 vehicles and 6 people at Lakeview Estate; the main events were a blue Ford F150 that entered twice (08:01 and 17:30), smoke at the warehouse at 16:02, a person loitering at the main gate at 00:01 and someone climbing the east fence at 02:33, with 16 alerts in total, 4 of them critical.
> 
> Key events:
> - 10:31 [medium] Drone at 72 m, above the 60 m site ceiling, 10:31.
> - 14:30 [high] Watchlisted Grey Hyundai Creta (Flagged grey Hyundai Creta (reported tailgating last week)) seen at main gate, 14:30.
> - 15:01 [medium] Wind 14.2 m/s exceeds the 12 m/s limit, 15:01.
> - 16:02 [critical] Grey smoke detected at warehouse, 16:02.
> - 16:31 [medium] Only 4 GPS satellites in view (minimum 6), 16:31.
> - 17:30 [medium] Blue Ford F150 entered twice today (08:01, 17:30).
> - 20:01 [high] Command link quality 0.18 (minimum 0.35), 20:01.
> - 21:03 [critical] Drone left the geofence at (101, 3) m, 21:03.
> - 23:56 [high] Person in dark hoodie on the property after hours at main gate, 23:56.
> - 00:01 [high] Person loitering at main gate, 00:01 (on scene 5 min).
> - 00:06 [critical] Person loitering at main gate, 00:06 (on scene 10 min).
> - 02:33 [critical] Person climbing the east fence - possible intrusion, 02:33.
> - 02:33 [high] Person on the property after hours at east fence, 02:33.
> - 03:30 [high] Unrecognised SUV at main gate after hours, 03:30.
> - 04:01 [high] Drone battery at 22% (limit 25%), 04:01.

**Q: Which alerts were critical?** (score 1.0, 0.0 s, tools: list_alerts)

> 4 alert(s):
> ALT-0005 16:02 [critical/security] Grey smoke detected at warehouse, 16:02. (frame #1801)
> ALT-0009 21:03 [critical/safety] Drone left the geofence at (101, 3) m, 21:03.
> ALT-0012 00:06 [critical/security] Person loitering at main gate, 00:06 (on scene 10 min). (frame #3406)
> ALT-0013 02:33 [critical/security] Person climbing the east fence - possible intrusion, 02:33. (frame #3874)

**Q: Should I be worried about the grey Hyundai Creta?** (score 1.0, 0.0 s, tools: recommend_actions)

> Recommended actions, highest risk first:
> 1. [critical] 16:02 Fire or smoke: Call the fire service, keep the drone on station for situational awareness and check the warehouse sprinklers.
> 2. [critical] 21:03 Geofence breach: Trigger RTB and check GNSS health; a position jump of this size usually means a bad fix.
> 3. [critical] 00:06 Loitering (escalated): Switch the drone to overwatch at the main gate, turn on the spotlight and speaker, and ask the guard to verify.
> 4. [critical] 02:33 Perimeter breach: Hold the drone over the breach point, keep the subject in frame, and notify on-call security and local police.
> 5. [high] 14:30 Watchlist match: Alert the owner, keep the vehicle in frame and log the plate for a police report.
> 6. [high] 20:01 Link degraded: Expect failsafe RTB; avoid the north side of the warehouse where the link shadow is.
> 7. [pattern] 3 after-hours person alert(s) involved the main gate: add a night overwatch hold there between 23:00 and 03:00 and consider a fixed IR camera.
> 8. [pattern] 6 flight-safety alerts today: schedule a battery and GNSS health check before tonight's sorties.

**Q: What should I do first?** (score 1.0, 0.0 s, tools: recommend_actions)

> Recommended actions, highest risk first:
> 1. [critical] 16:02 Fire or smoke: Call the fire service, keep the drone on station for situational awareness and check the warehouse sprinklers.
> 2. [critical] 21:03 Geofence breach: Trigger RTB and check GNSS health; a position jump of this size usually means a bad fix.
> 3. [critical] 00:06 Loitering (escalated): Switch the drone to overwatch at the main gate, turn on the spotlight and speaker, and ask the guard to verify.
> 4. [critical] 02:33 Perimeter breach: Hold the drone over the breach point, keep the subject in frame, and notify on-call security and local police.
> 5. [high] 14:30 Watchlist match: Alert the owner, keep the vehicle in frame and log the plate for a police report.
> 6. [high] 20:01 Link degraded: Expect failsafe RTB; avoid the north side of the warehouse where the link shadow is.
> 7. [pattern] 3 after-hours person alert(s) involved the main gate: add a night overwatch hold there between 23:00 and 03:00 and consider a fixed IR camera.
> 8. [pattern] 6 flight-safety alerts today: schedule a battery and GNSS health check before tonight's sorties.

**Q: Summarize the night between 22:00 and 04:00.** (score 1.0, 0.0 s, tools: timeline)

> 22:00-22:15 (88 frames): seen Person in security uniform, White Tesla Model 3. Person in security uniform first seen at main gate, 22:00.
> 23:45-00:00 (147 frames): seen Bird, Cat, Person in dark hoodie. Person in dark hoodie first seen at main gate, 23:56. ALERT [high] Person in dark hoodie on the property after hours at main gate, 23:56.
> 00:00-00:15 (156 frames): seen Bird, Person in dark hoodie, Person in security uniform. Bird first seen at main gate, 23:57. ALERT [high] Person loitering at main gate, 00:01 (on scene 5 min). ALERT [critical] Person loitering at main gate, 00:06 (on scene 10 min). Person in security uniform spotted at driveway, 00:09.
> 00:30-00:45 (88 frames): seen Person in security uniform, White Tesla Model 3. Person in security uniform spotted at driveway, 00:31. White Tesla Model 3 spotted at parking lot, 00:32.
> 02:30-02:45 (88 frames): seen Person in black jacket, Person in security uniform, White Tesla Model 3. Person in security uniform spotted at main gate, 02:30. ALERT [critical] Person climbing the east fence - possible intrusion, 02:33. Person first seen at east fence, 02:33. ALERT [high] Person on the property after hours at east fence, 02:33.
> 03:00-03:15 (88 frames): seen Person, Person in black jacket, Person in security uniform, White Tesla Model 3. Person in security uniform spotted at main gate, 03:00. Person in black jacket spotted at warehouse, 03:02. Person in black jacket spotted at east fence, 03:03.
> 03:30-03:45 (88 frames): seen Bird, Black Mahindra Scorpio, Person in security uniform, White Tesla Model 3. SUV first seen at main gate, 03:30. Person in security uniform spotted at main gate, 03:30. ALERT [high] Unrecognised SUV at main gate after hours, 03:30.
> (6 routine windows omitted)

**Q: Did the drone have any flight-safety problems?** (score 1.0, 0.0 s, tools: list_alerts)

> Flight-safety alerts:
> 6 alert(s):
> ALT-0001 10:31 [medium/safety] Drone at 72 m, above the 60 m site ceiling, 10:31.
> ALT-0004 15:01 [medium/safety] Wind 14.2 m/s exceeds the 12 m/s limit, 15:01.
> ALT-0006 16:31 [medium/safety] Only 4 GPS satellites in view (minimum 6), 16:31.
> ALT-0008 20:01 [high/safety] Command link quality 0.18 (minimum 0.35), 20:01.
> ALT-0009 21:03 [critical/safety] Drone left the geofence at (101, 3) m, 21:03.
> ALT-0016 04:01 [high/safety] Drone battery at 22% (limit 25%), 04:01.

### ollama:qwen2.5:7b

**Q: What objects were in the video?** (score 0.8, 15.36 s, tools: list_entities)

> The objects in the video include vehicles, people, animals, packages, and hazards. Specifically:
> 
> - Vehicles: Blue Ford F150 (2 visits), White Maruti Eeco (1 visit), Red Honda City (1 visit), Black Mahindra Scorpio (1 visit), White Tesla Model 3 (2 visits).
> - People: Gardener in green overalls (1 visit), Night guard in security uniform (4 visits), Person in brown uniform (1 visit), Person in white shirt (1 visit), Person in dark hoodie (1 visit), Person in black jacket (1 visit), Unknown person climbing the fence (1 visit).
> - Animals: Cat (multiple sightings), Dog (2 visits).
> - Packages: Brown package (1 visit).
> - Hazards: Grey smoke (1 visit).

**Q: How many times did the blue Ford F150 enter today?** (score 1.0, 8.67 s, tools: entity_profile)

> The blue Ford F150 entered the property 2 times today. The first entry was at 08:01 and the second at 17:30.

**Q: When was the second time?** (score 1.0, 3.1 s, tools: none)

> The second time the blue Ford F150 entered the property was at 17:30.

**Q: Was there any after-hours activity at the main gate?** (score 1.0, 8.68 s, tools: none)

> Yes, there were several instances of after-hours activity at the main gate:
> 
> - A person in a dark hoodie was seen on the property after hours at 23:56.
> - A person loitering at the main gate was observed from 00:01 to 00:06.
> 
> These incidents occurred between 22:00 and 06:00, which are quiet hours.

**Q: What happened at the warehouse in the afternoon?** (score 1.0, 5.17 s, tools: none)

> At 16:02, grey smoke was detected at the warehouse. This incident triggered a critical alert. The drone captured footage of the smoke from 16:00 to 16:15.

**Q: Which alerts were critical?** (score 1.0, 10.87 s, tools: none)

> The critical alerts are:
> 
> - 16:02 [critical] Grey smoke detected at warehouse.
> - 21:03 [critical] Drone left the geofence at (101, 3) m.
> - 00:06 [critical] Person loitering at main gate (on scene for 10 minutes).
> - 02:33 [critical] Person climbing the east fence - possible intrusion.
> 
> These alerts are marked as critical due to their severity.

**Q: Should I be worried about the grey Hyundai Creta?** (score 1.0, 11.73 s, tools: none)

> Based on the recent activity, you should monitor the grey Hyundai Creta closely. It was seen at the main gate at 14:30 and is flagged as a watchlisted vehicle due to reported tailgating behavior last week. This warrants attention to ensure no unauthorized access or suspicious activities.
> 
> Recommendations:
> 1. Increase surveillance of the main gate area.
> 2. Review footage from around 14:30 for any unusual activity.
> 3. Ensure all entry and exit points are secure.
> 
> Call `recommend_actions` for more detailed advice prioritized by risk.

**Q: What should I do first?** (score 1.0, 22.27 s, tools: recommend_actions)

> Based on the critical alerts and recent activity, you should prioritize the following actions:
> 
> 1. **Immediate Response to Fire or Smoke Alert**: Call the fire service immediately at 16:02. Keep the drone on station for situational awareness and check the warehouse sprinklers.
> 2. **Respond to Geofence Breach**: At 21:03, trigger the RTB (Return To Base) procedure and check GNSS health. A position jump of this size usually indicates a bad fix.
> 3. **Handle Loitering at Main Gate**: At 00:06, switch the drone to overwatch mode at the main gate, turn on the spotlight and speaker, and ask the guard to verify.
> 
> These actions address the most severe risks first.

**Q: Summarize the night between 22:00 and 04:00.** (score 1.0, 23.52 s, tools: none)

> Between 22:00 and 04:00, several notable events occurred:
> 
> 1. **Person Loitering at Main Gate**:
>    - At 00:01, a person loitered at the main gate (on scene for 5 minutes).
>    - At 00:06, another person was observed loitering at the main gate (on scene for 10 minutes).
> 
> 2. **Person Climbing East Fence**:
>    - At 02:33, a person was seen climbing the east fence, which is considered possible intrusion.
> 
> 3. **Unrecognized SUV at Main Gate**:
>    - At 03:30, an unrecognised Black Mahindra Scorpio was spotted at the main gate after hours.
> 
> 4. **Drone Battery Alert**:
>    - At 04:01, the drone battery dropped to 22% (limit is 25%).
> 
> These events indicate potential security concerns and warrant increased surveillance during these hours.

**Q: Did the drone have any flight-safety problems?** (score 1.0, 32.24 s, tools: list_alerts(category=safety))

> The drone experienced several flight-safety issues during the night:
> 
> 1. **Wind Exceeding Limit**: At 15:01, the wind speed reached 14.2 m/s, which exceeds the 12 m/s limit.
> 2. **GPS Satellite Count Low**: At 16:31, only 4 GPS satellites were in view, below the minimum of 6 required for optimal navigation.
> 3. **Command Link Quality Degraded**: At 20:01, the command link quality dropped to 0.18 (minimum 0.35), indicating potential communication issues.
> 4. **Geofence Breach**: At 21:03, the drone left the geofence at coordinates (101, 3) m.
> 5. **Battery Low**: At 04:01, the battery level was at 22% (limit is 25%).
> 
> These issues should be addressed to ensure safe operation of the drone in the future.
