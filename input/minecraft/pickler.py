import pickle

# 1. Define your data (following your format)
my_world_data = {
    'default': ((0,64), (56, 86), (0, 64)),
    'swampSmall': ((-80,-63), (60,70), (-32,-15))
}

# 2. Open a file in 'wb' mode (Write Binary)
with open('primordial_coords_dict.pkl', 'wb') as f:
    # 3. Save the object to the file
    pickle.dump(my_world_data, f)

print("File saved successfully!")