# Moneyline 4-Step Entry – TradingView-indikatorer (Pine Script v6)

Återskapande av indikatorpaketet från skärmbilderna (NQ1!, 1-min).

## ⭐ Allt-i-ett: `moneyline_all_in_one.pine`
Ett enda skript som ritar allt. Pris-delarna (Moneyline, zoner, kanal, signaler, SL/TP,
checklista) läggs i huvudgrafen med `force_overlay`, och Reversal (CCI-candles) +
Momentum-histogram ritas **staplade i en gemensam panel** under grafen
(Reversal överst runt 0, Momentum under runt −350, normaliserat till ±100).
Du kan stänga av endera i inställningarna under "Nedre panel" – den som visas centreras då på 0.

> TradingView låter inte ett skript skapa *två* separata paneler, därför delar de på en.

## Separata skript (alternativ)
Vill du ha tre separata paneler som i bilden, använd i stället dessa tre:

| Fil | Panel | Vad den visar |
|---|---|---|
| `moneyline_4step_entry.pine` | Prisgrafen | Moneyline (ATR-trail), verifierade S/R-zoner, regressionskanal, Sell/Buy-signal med Entry, SL, TP1–TP3, 4-stegs checklista |
| `moneyline_momentum.pine` | Egen panel | Momentum-histogram (grön/orange/röd) + vit utjämnad linje + squeeze-prickar |
| `moneyline_reversal.pine` | Egen panel | CCI som candles (blå/röd), signallinje, OB-zon 100–200, ▼/▲ "Verified Reversal" |

## De fyra stegen (säljexemplet i bilden)
1. **Verified Resistance** – priset har testat en resistanszon som bekräftats av minst *N* tester (standard 2) inom de senaste 15 staplarna.
2. **Moneyline Cross** – priset stänger under Moneyline (trenden vänder), inom 5 staplar.
3. **Negative Momentum** – momentum-histogrammet avtar (orange/röd stapel).
4. **Verified Reversal** – CCI har varit överköpt (≥100) och ligger nu under sin signallinje.

När alla fyra är sanna på en stängd stapel ritas **Sell** + nivåer. Köp är spegelvänt.

## Risk / targets
- **SL**: högsta high senaste 5 staplar + 4 ticks (eller ATR-läge).
- **TP1 / TP2 / TP3 = 1R / 2R / 3,5R** – matchar bilden: Entry 29668, SL 29684,50 (risk 16,5) → TP1 29651,50, TP2 29635, TP3 29610.
- Valfritt: break-even efter TP1, stäng vid motsatt Moneyline-kors.

## Installation
1. TradingView → *Pine Editor* → *New* → klistra in ett skript → *Save* → *Add to chart*.
2. Upprepa för de två panelskripten.
3. Larm: *Create alert* → välj "Moneyline" → "Any alert() function call" (ger meddelande med Entry/SL/TP).

> Obs: den ursprungliga indikatorns exakta formler är inte offentliga – detta är en
> funktionell rekonstruktion utifrån bilderna. Justera längder/multiplikatorer efter marknad och tidsram.
