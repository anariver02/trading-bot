# Realised volatility of the four option stocks, from the one-minute moves of each day (480 minutes a day, 252 days a year)
from load import *

for d in DAYS:
    m = mins(d)[OP]
    g = m.index.to_series().diff().dt.total_seconds() / 60
    r = np.log(m).diff()[g == 1]
    print(d, (100 * np.sqrt((r**2).mean() * 480 * 252)).round(0).to_dict())
