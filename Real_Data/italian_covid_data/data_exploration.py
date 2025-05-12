import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px

# Paths to CSV files
REGION_CSV = 'Real_Data/italian_covid_data/dpc-covid19-ita-regioni.csv'
PROVINCE_CSV = 'Real_Data/italian_covid_data/dpc-covid19-ita-province.csv'
POPULATION_CSV = 'Real_Data/italian_covid_data/popolazione-istat-regione-range.csv'

# Load data
region_df = pd.read_csv(REGION_CSV, parse_dates=['data'])
province_df = pd.read_csv(PROVINCE_CSV, parse_dates=['data'])
pop_df = pd.read_csv(POPULATION_CSV)

# Choose target region and province
region_name = 'Lombardia'
province_name = 'Milano'

# Filter data
lomb = region_df[region_df['denominazione_regione'] == region_name].sort_values('data')
milan = province_df[province_df['denominazione_provincia'] == province_name].sort_values('data')

# Compute daily new cases
lomb['nuovi_positivi_2'] = lomb['totale_casi'].diff().fillna(0) #  (this is just a check to make sure that lomb already has them)
milan['nuovi_positivi'] = milan['totale_casi'].diff().fillna(0)

# Get full population of Lombardy
pop_lomb = pop_df.loc[pop_df['denominazione_regione'] == region_name, 'totale_generale'].sum()

# Get an estimate of the population
daily_swabs = lomb['tamponi'].diff().fillna(0)
swab_prob = (daily_swabs / pop_lomb).mean()
print(f"Daily swab probability in {region_name}: {swab_prob:.6f}")

# Interactive Plotly line for region
px.line(
    lomb,
    x='data',
    y=['nuovi_positivi', 'variazione_totale_positivi'],
    title=f'Daily New COVID-19 Cases in {region_name}',
    labels={'data': 'Date', 'nuovi_positivi': 'New Cases'}
).show()

# Interactive plot for province
fig = px.line(milan, x='data', y='nuovi_positivi',
              title=f'Daily New COVID-19 Cases in {province_name}')
fig.show()

#### weekly data #####

# Set datetime index for resampling
lomb.set_index('data', inplace=True)
milan.set_index('data', inplace=True)

# Weekly aggregation: sum new cases for each week
weekly_lomb = lomb.resample('W').sum(numeric_only=True)[['nuovi_positivi']]
weekly_lomb.reset_index(inplace=True)

weekly_milan = milan.resample('W').sum(numeric_only=True)[['nuovi_positivi']]
weekly_milan.reset_index(inplace=True)

# Plot weekly aggregated new cases for region
fig_region_weekly = px.line(
    weekly_lomb,
    x='data',
    y='nuovi_positivi',
    title=f'Weekly New COVID-19 Cases in {region_name}',
    labels={'data': 'Week', 'nuovi_positivi': 'New Cases (Weekly)'}
)
fig_region_weekly.show()

# Plot weekly aggregated new cases for province
fig_province_weekly = px.line(
    weekly_milan,
    x='data',
    y='nuovi_positivi',
    title=f'Weekly New COVID-19 Cases in {province_name}',
    labels={'data': 'Week', 'nuovi_positivi': 'New Cases (Weekly)'}
)
fig_province_weekly.show()


# Prepare time series for simulation (pre-2021-07-21)
y = lomb.loc[lomb['data'] < '2021-07-21', 'nuovi_positivi'].values
Y = y.reshape(-1, 1, 1)
N = int(pop_lomb)