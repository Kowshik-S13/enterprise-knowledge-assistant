# NR-200 Autonomous Mobile Robot — Product Specification

The NR-200 is Northwind's flagship autonomous mobile robot (AMR) for warehouses and factories.
It moves pallets and carts between stations without fixed infrastructure such as magnetic tape
or QR codes. The NR-200X is a heavy-duty variant.

## Key Specifications

| Specification        | NR-200                         | NR-200X                        |
|----------------------|--------------------------------|--------------------------------|
| Payload              | 150 kg                         | 600 kg                         |
| Top speed            | 2.0 m/s                        | 1.5 m/s                        |
| Battery              | 48 V, 60 Ah LFP                | 48 V, 105 Ah LFP               |
| Runtime              | Up to 10 hours                 | Up to 8 hours                  |
| Charging             | 0–80% in 90 minutes            | 0–80% in 120 minutes           |
| Navigation           | 360° LiDAR + 3D depth cameras  | 360° LiDAR + 3D depth cameras  |
| Dimensions (L×W×H)   | 900 × 650 × 350 mm             | 1,300 × 900 × 380 mm           |
| Weight               | 120 kg                         | 310 kg                         |
| IP rating            | IP54                           | IP54                           |
| List price (USD)     | 38,500                         | 61,000                         |

## Software

Every robot runs **FleetOS**, Northwind's fleet-management platform. FleetOS handles mission
scheduling, traffic management for up to 500 robots per site, automatic charging, and
integrations with warehouse management systems (SAP EWM, Manhattan, Blue Yonder) through a
REST API. FleetOS is licensed per robot at USD 1,800 per robot per year.

## Safety

The NR-200 is certified to ISO 3691-4 and ANSI/RIA R15.08. It slows down automatically when
people are detected within 2 m and performs a safety stop within 0.5 m. Emergency stop
buttons are located on all four sides.

## Warranty and Support

- Standard warranty: **3 years or 10,000 operating hours**, whichever comes first, covering
  parts and labour.
- The battery is covered for 3 years or 3,000 charge cycles; capacity below 70% within that
  period qualifies for a free replacement.
- Extended warranty (years 4–5) costs USD 4,200 per robot.
- Support SLAs: Priority 1 (fleet down) — 2-hour response, 24/7; Priority 2 — next business
  day.

## Maintenance

Recommended preventive maintenance every 2,000 operating hours: wheel and caster inspection,
LiDAR window cleaning, firmware updates, and a battery health check. Typical maintenance time
is 45 minutes per robot.

## Error Codes and Troubleshooting

The robot shows a fault code on its status display and in FleetOS. The robot pauses its
mission for every code below until the fault is cleared.

| Code  | Meaning                                   | What to do                                                                                                   | Warranty                                                                                       |
|-------|-------------------------------------------|--------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------|
| E-104 | LiDAR window obstructed or dirty          | Clean the LiDAR window with a dry microfibre cloth, then resume the mission from FleetOS.                     | Not a fault; routine maintenance.                                                              |
| E-217 | Drive motor over-temperature              | Stop the robot and let it cool for **30 minutes**. If E-217 appears more than twice in 24 hours, open a Priority 2 support ticket. | Covered by the standard warranty, unless the robot was operated above its rated payload.      |
| E-305 | Battery cell imbalance                    | Charge to 100% and leave the robot on the charger for 2 more hours to rebalance the cells.                    | Covered by the battery warranty (3 years or 3,000 charge cycles).                              |
| E-412 | Safety scanner fault                      | The robot locks out. Do not override it. Open a Priority 1 support ticket.                                    | Covered by the standard warranty.                                                              |
| E-550 | Disconnected from FleetOS for 5+ minutes   | The robot finishes its current move and parks. Check Wi-Fi coverage at the robot's last position.             | Not a hardware fault; check the site network.                                                  |
