"""Large cities, countries and regions as they stand in a job title line, so "Backend Developer,
Berlin" does not make Berlin the employer. A place that is missing here only means the letter
asks about the wrong name; a company that shares a place's name is asked for instead of guessed.
"""

from __future__ import annotations

import re

_PLACES = """
Amsterdam|Ankara|Antwerp|Athens|Atlanta|Auckland|Austin|Bangalore|Bangkok|Barcelona|Basel|Beijing
Belfast|Belgrade|Bengaluru|Berlin|Bern|Birmingham|Bogota|Bologna|Bonn|Boston|Bratislava|Bremen
Brisbane|Bristol|Brussels|Bucharest|Budapest|Buenos Aires|Cairo|Calgary|Cape Town|Cardiff
Chennai|Chicago|Chittagong|Cologne|Copenhagen|Dallas|Delhi|Denver|Detroit|Dhaka|Doha|Dresden
Dubai|Dublin|Dusseldorf|Edinburgh|Eindhoven|Frankfurt|Geneva|Glasgow|Gothenburg|Hamburg|Hanoi
Hanover|Helsinki|Ho Chi Minh City|Hong Kong|Houston|Hyderabad|Islamabad|Istanbul|Jakarta
Johannesburg|Karachi|Kathmandu|Krakow|Kuala Lumpur|Kyiv|Lagos|Lahore|Leeds|Leipzig|Lisbon
Liverpool|Ljubljana|London|Los Angeles|Lyon|Madrid|Malaga|Manchester|Manila|Melbourne
Mexico City|Miami|Milan|Montreal|Mumbai|Munich|Nairobi|Naples|New York|New York City|Newcastle
Nuremberg|Oslo|Ottawa|Paris|Perth|Philadelphia|Porto|Prague|Pune|Riga|Riyadh|Rome|Rotterdam
San Diego|San Francisco|Santiago|Sao Paulo|Seattle|Seoul|Shanghai|Sheffield|Singapore|Sofia
Stockholm|Stuttgart|Sydney|Taipei|Tallinn|Tel Aviv|The Hague|Tokyo|Toronto|Turin|Utrecht
Valencia|Vancouver|Vienna|Vilnius|Warsaw|Washington|Washington DC|Zagreb|Zurich
Argentina|Australia|Austria|Bangladesh|Belgium|Brazil|Bulgaria|Canada|Chile|China|Croatia
Czech Republic|Czechia|Denmark|Egypt|England|Estonia|Finland|France|Germany|Greece|Hungary|India
Indonesia|Ireland|Israel|Italy|Japan|Kenya|Latvia|Lithuania|Luxembourg|Malaysia|Mexico|Nepal
Netherlands|The Netherlands|New Zealand|Nigeria|Northern Ireland|Norway|Pakistan|Philippines
Poland|Portugal|Romania|Saudi Arabia|Scotland|Serbia|Slovakia|Slovenia|South Africa|South Korea
Spain|Sweden|Switzerland|Taiwan|Thailand|Turkey|UAE|UK|Ukraine|United Arab Emirates
United Kingdom|United States|USA|Vietnam|Wales|California|Texas|Europe|EMEA|EU|Worldwide
"""
PLACES = frozenset(p.strip().lower() for p in re.split(r"[|\n]", _PLACES) if p.strip())
_AROUND = re.compile(
    r"^(?:greater|central|north|south|east|west)\s+|\s+(?:area|region|office)$", re.I
)


def is_known_place(name: str) -> bool:
    """ "Berlin", "Greater London", "Munich area"; never "Berlin Analytics"."""
    plain = " ".join(name.strip(" .").split())
    return plain.lower() in PLACES or _AROUND.sub("", plain).lower() in PLACES
