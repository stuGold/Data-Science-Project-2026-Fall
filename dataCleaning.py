import pyreadr

result = pyreadr.read_r("legosets1.rda")   
df = result["legosets"]                     
df.to_json("legosets_input_data.json", orient="records", indent=2, date_format="iso")
