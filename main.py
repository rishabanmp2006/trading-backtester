from utils import *
from optimizer import optimize
import config
import time

start=time.time()

print("Loading Data...")

df=load_data(config.DATA_5M)

print("Indicators...")

df=add_indicators(df)

df=market_structure(df)

df=precompute_emas(df)

print("Starting Optimizer...")

optimize(df)

print()

print("Finished")

print(f"Time : {round(time.time()-start,2)} seconds")