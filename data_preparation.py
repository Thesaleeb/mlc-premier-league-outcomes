"""Recreate the data preparation in memory to check the saved dataset."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from milestone2.experiment import SEED, KEYS, HISTORY, NUMERIC, CATEGORICAL, dates, require


def personalised_sample(source):
    """Select the same 75% sample using the student ID as the seed."""
    selected_rows, _ = train_test_split(
        source.index, train_size=0.75, stratify=source['FTR'], random_state=SEED
    )
    return source.loc[selected_rows].copy()


def historical_features(source):
    """Use each team's last five matches strictly before the current date."""
    history = source.copy()
    history['Date'] = dates(history)
    require(not history.duplicated(KEYS).any(), 'Duplicate source match keys.')
    require(history['FTR'].isin(['H', 'D', 'A']).all(), 'Invalid source result.')
    require(history[['FTHG', 'FTAG']].notna().all().all(), 'Missing historical goals.')
    team_rows = []
    for match in history.itertuples(index=False):
        for team, scored, conceded, winning_label in [
            (match.HomeTeam, match.FTHG, match.FTAG, 'H'),
            (match.AwayTeam, match.FTAG, match.FTHG, 'A'),
        ]:
            won = match.FTR == winning_label
            team_rows.append({'Team': team, 'Date': match.Date, 'GoalsFor': scored,
                              'GoalsAgainst': conceded, 'Win': int(won),
                              'Points': 3 if won else int(match.FTR == 'D')})
    team_history = pd.DataFrame(team_rows).sort_values(['Team', 'Date'], kind='stable')
    features = []
    for match in history[KEYS].itertuples(index=False):
        match_features = dict(zip(KEYS, match))
        for side, team in [('home', match.HomeTeam), ('away', match.AwayTeam)]:
            # Excluding the whole current date also excludes other same-day games.
            earlier = (team_history['Team'] == team) & (team_history['Date'] < match.Date)
            previous_matches = team_history.loc[earlier].tail(5)
            match_features[f'{side}_last5_points'] = float(previous_matches['Points'].sum())
            match_features[f'{side}_last5_wins'] = int(previous_matches['Win'].sum())
            if previous_matches.empty:
                goals_scored = goals_conceded = 0.0
            else:
                goals_scored = float(previous_matches['GoalsFor'].mean())
                goals_conceded = float(previous_matches['GoalsAgainst'].mean())
            match_features[f'{side}_last5_avg_goals_scored'] = goals_scored
            match_features[f'{side}_last5_avg_goals_conceded'] = goals_conceded
        features.append(match_features)
    result = pd.DataFrame(features)[KEYS + HISTORY]
    result['Date'] = result['Date'].dt.strftime('%d/%m/%Y')
    return result


def cleaned_features(enriched, config):
    """Select the existing features; leave learned preprocessing unfitted."""
    result = enriched.copy()
    parsed = dates(result)
    require(result['FTR'].isin(['H', 'D', 'A']).all(), 'Invalid target.')
    require(not result.duplicated(KEYS).any(), 'Duplicate personalised matches.')
    times = result['Time'].astype('string').str.strip().replace('', pd.NA)
    valid = times.str.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d').fillna(False)
    require((times.isna() | valid).all(), 'Malformed kickoff time.')
    result['Time'] = times
    result['kickoff_hour'] = pd.to_numeric(times.str.split(':').str[0], errors='coerce')
    result['match_month'] = parsed.dt.month
    result['match_day_of_week'] = parsed.dt.dayofweek
    for column in CATEGORICAL:
        values = result[column].astype('string').str.strip().replace('', pd.NA)
        result[column] = values.astype(object).where(values.notna(), np.nan)
    require(config['model_features'] == NUMERIC + CATEGORICAL, 'Feature configuration changed.')
    return result[config['selected_features'] + ['FTR']].copy()
