| backend | answer score | grounded | median latency |
|---|---|---|---|
| offline | 0.70 | 100% | 0.0 s |
| ollama:qwen2.5:7b | 0.81 | 100% | 7.51 s |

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

**Q: Was there any after-hours activity at the main gate?** (score 0.0, 0.01 s, tools: search_footage)

> [interpreted as sightings: zone=main_gate]
> 31 sighting(s) of 17 distinct entity(ies) (Each line is one patrol pass that saw the entity. Passes are not visits or entries: use entity_profile to count visits.)
> 08:00  Person at main gate (1 frames, e.g. #359)
> 08:01  Blue Ford F150 (pickup truck) at main gate [entering] (1 frames, e.g. #365)
> 08:01  Bird at main gate (1 frames, e.g. #365)
> 08:30  White Tesla Model 3 (sedan) at main gate [exiting] (13 frames, e.g. #441)
> 09:01  Blue Ford F150 (pickup truck) at main gate [exiting] (1 frames, e.g. #541)
> 10:00  Cat at main gate [standing] (1 frames, e.g. #713)
> 11:00  White Maruti Eeco (van) at main gate [entering] (11 frames, e.g. #881)
> 13:00  Red Honda City (sedan) at main gate [entering] (12 frames, e.g. #1233)
> 13:30  Person at main gate (1 frames, e.g. #1323)
> 14:30  Grey Hyundai Creta (suv) at main gate [parked] (12 frames, e.g. #1497)
> 17:30  Blue Ford F150 (pickup truck) at main gate [entering] (12 frames, e.g. #2025)
> 17:30  Person at main gate (1 frames, e.g. #2028)
> 18:30  Blue Ford F150 (pickup truck) at main gate [exiting] (11 frames, e.g. #2201)
> 19:00  White Tesla Model 3 (sedan) at main gate [entering] (12 frames, e.g. #2290)
> 20:00  Person at main gate (1 frames, e.g. #2467)
> ... 16 more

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

**Q: Summarize the night between 22:00 and 04:00.** (score 0.0, 0.0 s, tools: search_footage)

> [interpreted as fulltext: start=22:00, end=04:00; text=summarize night]
> No frames matched.

**Q: Did the drone have any flight-safety problems?** (score 0.0, 0.0 s, tools: search_footage)

> [interpreted as fulltext: no filters; text=drone have flight-safety problems]
> No frames matched.

### ollama:qwen2.5:7b

**Q: What objects were in the video?** (score 0.8, 46.77 s, tools: list_entities)

> The objects in the video include vehicles, people, animals, packages, and hazards. Specifically:
> 
> - Vehicles: Blue Ford F150 (2 visits), White Maruti Eeco (1 visit), Red Honda City (1 visit), Black Mahindra Scorpio (1 visit), White Tesla Model 3 (2 visits).
> - People: Person in brown uniform (1 visit), Gardener (1 visit), Night guard (1 visit), Person in white shirt (1 visit), Person in dark hoodie (1 visit), Person in black jacket (1 visit), Person climbing the east fence (1 visit).
> - Animals: Cat (multiple sightings), Dog (sighting).
> - Packages: Brown package (1 visit).
> - Hazards: Grey smoke (1 visit).

**Q: How many times did the blue Ford F150 enter today?** (score 1.0, 7.73 s, tools: entity_profile)

> The blue Ford F150 entered the property 2 times today. The first entry was at 08:01 and the second at 17:30.

**Q: When was the second time?** (score 1.0, 2.52 s, tools: none)

> The second time the blue Ford F150 entered the property was at 17:30.

**Q: Was there any after-hours activity at the main gate?** (score 1.0, 5.42 s, tools: none)

> Yes, there were instances of after-hours activity at the main gate:
> 
> - A person in a dark hoodie was seen on the property after hours at 23:56.
> - Another person loitered at the main gate between 00:01 and 00:06.

**Q: What happened at the warehouse in the afternoon?** (score 1.0, 2.58 s, tools: none)

> At 16:02, grey smoke was detected at the warehouse. This incident triggered a critical alert.

**Q: Which alerts were critical?** (score 1.0, 8.72 s, tools: none)

> The following alerts were critical:
> 
> - 16:02 [critical] Grey smoke detected at warehouse.
> - 21:03 [critical] Drone left the geofence at (101, 3) m.
> - 00:06 [critical] Person loitering at main gate (on scene for 10 minutes).
> - 02:33 [critical] Person climbing the east fence - possible intrusion.

**Q: Should I be worried about the grey Hyundai Creta?** (score 1.0, 7.29 s, tools: none)

> Yes, you should be concerned about the grey Hyundai Creta. It was flagged as a watchlisted vehicle due to reported tailgating last week. The drone footage shows it entered the property at 14:30 and remained for about a minute. Given its history of suspicious behavior, monitor any future sightings closely and report them immediately.

**Q: What should I do first?** (score 0.0, 11.05 s, tools: none)

> First, review the recent sightings of the grey Hyundai Creta to ensure it is not present on your property now. Then, take the following steps:
> 
> 1. **Monitor the Property**: Keep an eye out for any unusual activity.
> 2. **Report Suspicious Activity**: If you see the vehicle or anyone acting suspiciously, contact local law enforcement immediately.
> 3. **Review Drone Footage**: Check the footage from 14:30 to confirm the vehicle has left and there are no ongoing issues.
> 
> By taking these steps, you can help ensure the security of your property.

**Q: Summarize the night between 22:00 and 04:00.** (score 1.0, 21.06 s, tools: none)

> Between 22:00 and 04:00, several notable events occurred:
> 
> 1. **Person Loitering at Main Gate**:
>    - At 00:01, a person loitered at the main gate (on scene for 5 minutes).
>    - At 00:06, another person was seen loitering at the main gate (on scene for 10 minutes).
> 
> 2. **Person Climbing East Fence**:
>    - At 02:33, a person was observed climbing the east fence, which is considered possible intrusion.
> 
> 3. **Unrecognized SUV at Main Gate**:
>    - At 03:30, an unrecognised Black Mahindra Scorpio was seen at the main gate after hours.
> 
> 4. **Command Link Quality Issue**:
>    - At 20:01, there was a critical alert indicating low command link quality (0.18, minimum 0.35).
> 
> These events highlight potential security concerns and should be monitored closely.

**Q: Did the drone have any flight-safety problems?** (score 0.25, 6.74 s, tools: none)

> Yes, the drone experienced a flight-safety issue:
> 
> - At 21:03, it left the geofence at coordinates (101, 3) m, triggering a critical alert.
> 
> This indicates that the drone may have had navigation or geofencing issues. It's important to address this to ensure the safety and reliability of future patrols.
