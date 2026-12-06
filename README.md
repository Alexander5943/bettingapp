# ⚽ Matchanalys – AI för herrfotboll

Appen analyserar topplagens matcher, tränar på gamla matcher och letar efter luckor där oddsen brukar ha fel.
Allt körs gratis i GitHub. Sidan uppdateras själv två gånger per dag.

## Vad den täcker
- **Ligor:** Premier League, La Liga, Serie A, Bundesliga, Ligue 1, Eredivisie, Primeira Liga, Championship, Allsvenskan
- **Turneringar:** Champions League, Europa League, Conference League och cuper (via ClubElo)
- **Historik:** alla matcher sedan 2012/13 med resultat, skott, hörnor, kort, domare och odds

## Vad AI:n tittar på (över 80 faktorer per match)
| Område | Exempel |
|---|---|
| Styrka | Elo-tal, styrkeskillnad, hemmafördel |
| Form | poäng, mål, skott på mål, hörnor, kort senaste 3 och 6 matcherna, hemma-/bortaform, sviter |
| Tur | mål jämfört med skott på mål (lag som haft tur brukar svalna) |
| Tabell & motivation | plats, poäng till ledning / CL / Europa / nedflyttning, omgångar kvar, "inget att spela för" |
| Schema | vilodagar, matcher senaste 14 dagarna, dagar till nästa match, hur svår nästa match är, cupmatch nära |
| Derby | lista över derbyn i `src/config.py` |
| Odds | oddset jämfört med vad det *brukar* vara vid samma styrkeskillnad (din teori!) och jämfört med lagets senaste matcher |
| Domare | domarens kortsnitt |
| Skador | spelare som saknas (valfritt, se nedan) |

## Hur den tränar
1. Den lär sig på t.ex. 2012–2018 och gissar 2019, som den aldrig sett.
2. Sen lär den sig på 2012–2019 och gissar 2020. Och så vidare fram till idag.
3. Varje gissning jämförs med spelbolagens odds. Resultatet syns under fliken **Facit**.

Mönsterjägaren (fliken **Mönster**) hittar mönster på de äldre säsongerna och testar dem på de nyare.
Bara mönster som håller i båda delarna märks "Håller i test".

## Kom igång (en gång)
1. Lägg filerna i ett GitHub-repo (t.ex. `bettingapp`).
2. **Settings → Actions → General → Workflow permissions:** välj *Read and write permissions*.
3. **Actions → Uppdatera analys → Run workflow.** Första körningen tar ca 5–10 minuter.
4. **Settings → Pages:** Source = *Deploy from a branch*, Branch = `main`, mapp = `/docs`.
5. Öppna länken på mobilen och välj *Lägg till på hemskärmen*.

### Skador (valfritt, gratis)
1. Skapa ett gratiskonto på api-football.com och kopiera din nyckel.
2. **Settings → Secrets and variables → Actions → New repository secret**
   Namn: `APIFOOTBALL_KEY`, värde: din nyckel.

## Filer
| Fil | Gör |
|---|---|
| `src/fetch.py` | hämtar data |
| `src/features.py` | räknar ut faktorerna |
| `src/model.py` | AI-modellen och det ärliga testet |
| `src/patterns.py` | mönsterjägaren – lägg till egna teorier i `HYPOTHESES` |
| `src/build.py` | kör allt och skapar `docs/data/*.json` |
| `docs/index.html` | mobilsidan |
| `.github/workflows/update.yml` | schemat som kör allt automatiskt |

## Ärligt
Spelbolagens odds är mycket svåra att slå. Lita på fliken Facit, inte på enskilda matcher.
Spela bara för pengar du har råd att förlora. Stöd: Stödlinjen.se, 020-81 91 00.
