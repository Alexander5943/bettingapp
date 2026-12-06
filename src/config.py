"""Inställningar för bettingappen. Ändra här om du vill lägga till ligor eller ändra gränser."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "docs" / "data"

# Ligor från football-data.co.uk ("main" = full statistik: skott, hörnor, kort, domare)
MAIN_LEAGUES = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "I1": "Serie A",
    "D1": "Bundesliga",
    "F1": "Ligue 1",
    "N1": "Eredivisie",
    "P1": "Primeira Liga",
    "E1": "Championship",
}
# Ligor i "new"-formatet (bara resultat + odds, inga hörnor/kort)
EXTRA_LEAGUES = {
    "SWE": "Allsvenskan",
}

FIRST_SEASON = 2012          # 2012/13 och framåt
BASE_URL = "https://www.football-data.co.uk"

# Turneringar från ClubElo (CL, EL, ECL m.m.)
CLUBELO_FIXTURES = "http://api.clubelo.com/Fixtures"
CUP_NAMES = {
    "CL": "Champions League", "EL": "Europa League", "ECL": "Conference League",
    "UCL": "Champions League", "UEL": "Europa League", "UECL": "Conference League",
}

# Valfritt: API-Football för skador (sätt hemligheten APIFOOTBALL_KEY i GitHub)
APIFOOTBALL_URL = "https://v3.football.api-sports.io"
APIFOOTBALL_LEAGUES = {"E0": 39, "SP1": 140, "I1": 135, "D1": 78, "F1": 61, "N1": 88, "P1": 94, "SWE": 113, "E1": 40}

# Modell
ELO_K = 20
ELO_HOME = 65
VALUE_EDGE = 0.05            # spelförslag bara när modellen ser minst 5 % fördel
MIN_TRAIN_SEASONS = 3

# Derbyn: lag i samma stad/region eller med klassisk rivalitet.
DERBIES = [
    {"Arsenal", "Tottenham"}, {"Arsenal", "Chelsea"}, {"Chelsea", "Tottenham"},
    {"Chelsea", "Fulham"}, {"West Ham", "Tottenham"}, {"West Ham", "Millwall"},
    {"Crystal Palace", "Brighton"}, {"Man City", "Man United"}, {"Liverpool", "Everton"},
    {"Liverpool", "Man United"}, {"Newcastle", "Sunderland"}, {"Aston Villa", "Birmingham"},
    {"Nott'm Forest", "Derby"}, {"Leeds", "Man United"}, {"Southampton", "Portsmouth"},
    {"Real Madrid", "Ath Madrid"}, {"Real Madrid", "Barcelona"}, {"Barcelona", "Espanol"},
    {"Sevilla", "Betis"}, {"Ath Bilbao", "Sociedad"}, {"Valencia", "Levante"}, {"Valencia", "Villarreal"},
    {"Getafe", "Ath Madrid"}, {"Real Madrid", "Getafe"}, {"Real Madrid", "Rayo Vallecano"},
    {"Inter", "Milan"}, {"Roma", "Lazio"}, {"Juventus", "Torino"}, {"Genoa", "Sampdoria"},
    {"Juventus", "Inter"}, {"Napoli", "Roma"}, {"Fiorentina", "Juventus"},
    {"Dortmund", "Schalke 04"}, {"Bayern Munich", "Dortmund"}, {"Hamburg", "Werder Bremen"},
    {"Hamburg", "St Pauli"}, {"FC Koln", "M'gladbach"}, {"Union Berlin", "Hertha"},
    {"Paris SG", "Marseille"}, {"Lyon", "St Etienne"}, {"Nice", "Monaco"}, {"Lille", "Lens"},
    {"Ajax", "Feyenoord"}, {"Ajax", "PSV Eindhoven"}, {"Feyenoord", "PSV Eindhoven"},
    {"Benfica", "Sp Lisbon"}, {"Porto", "Benfica"}, {"Porto", "Sp Lisbon"},
    {"AIK", "Djurgarden"}, {"AIK", "Hammarby"}, {"Djurgarden", "Hammarby"},
    {"Malmo FF", "Helsingborg"}, {"IFK Goteborg", "Hacken"}, {"IFK Goteborg", "Malmo FF"},
    {"IFK Goteborg", "AIK"}, {"Norrkoping", "Linkoping"},
]
