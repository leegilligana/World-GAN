import pickle

# 1. Define your data (following your format)
apoth_world_data = {'snow_forest': ((1535, 1626), (64, 107), (-3307, -3219)), 'swamp': ((-2753, -2702), (56, 87), (3242, 3296)), 'swamp2': ((-2700, -2673), (56, 87), (3049, 3089)), 'bay_structure': ((-1087, -980), (44, 141), (4832, 4939)), 'jungle': ((4243, 4347), (64, 110), (4065, 4168)), 'volcano': ((725, 1073), (46, 169), (4850, 5154)), 'volcano_2': ((-3253, -2909), (79, 253), (165, 469)), 'white_temple': ((3272, 3344), (79, 121), (3340, 3412)), 'simple_beach': ((606, 695), (39, 64), (-688, -629)), 'oasis': ((-3102, -2941), (111, 146), (2574, 2708)), 'desert': ((-3219, -3132), (116, 128), (2628, 2717)), 'vanilla_village': ((25165, 25286), (55, 88), (-770, -634)), 'plains': ((1082, 1167), (65, 103), (1110, 1186)), 'ruins': ((1026, 1077), (63, 73), (1088, 1152)), 'vanilla_mineshaft': ((24987, 25029), (20, 38), (-799, -754)), 'beach_palms': ((-152, -7), (36, 92), (4672, 4811)), 'Fortress_Island': ((4515, 4583), (43, 153), (1546, 1621)), 'Firteid_Village': ((3675, 4036), (59, 153), (3429, 3600)), 'dark_forest': ((1400, 1567), (65, 127), (1488, 1646)), 'Mossfield_Village': ((4086, 4184), (50, 101), (1639, 1808)), 'Rainbow_Desert': ((-3309, -3109), (116, 137), (2957, 3109)), 'Highfall_Village': ((5838, 6195), (51, 155), (-1222, -1026)), 'lava_lake': ((-2634, -2322), (63, 153), (4728, 5005))}
aliases = {
    'acacia_wood': ('light tree wood', 'tree'),
    'air': ('air, sky, void, emptiness', 'air'),
    'andesite': ('andesite found on the ground', 'ground'),
    'birch_leaves': ('light tree leaves', 'tree'),
    'brown_concrete': ('brown stone found on the ground', 'ground'),
    'brown_concrete_powder': ('rugged brown stone found on the ground', 'ground'),
    'clay': ('clay on the ground', 'ground'),
    'coarse_dirt': ('coarse dirt on the ground', 'ground'),
    'dark_oak_leaves': ('dark tree leaves', 'tree'),
    'dark_oak_wood': ('dark tree wood', 'tree'),
    'dirt': ('dirt makes up the ground', 'ground'),
    'grass_block': ('green dirt found on the ground', 'ground'),
    'green_terracotta': ('green stone block making up the ground', 'ground'),
    'iron_bars': ('rock outcropping, decorative', 'decor'),
    'jungle_sapling': ('small tree', 'tree'),
    'kelp': ('kelp tends to reside underwater', 'water'),
    'kelp_plant': ('kelp plants tend to reside underwater', 'water'),
    'lily_pad': ('lily pads tend to rest on the waters surface', 'water'),
    'lime_terracotta': ('green terracotta making up the ground', 'ground'),
    'gravel': ('gravel found on the ground', 'ground'),
    'oak_button': ('knoll on a tree, decorative', 'decor'),
    'oak_fence': ('tree branch', 'tree'),
    'sea_pickle': ('coral found at bottom of water', 'water'),
    'seagrass': ('seaweed found underwater', 'water'),
    'stone': ('stone making up the ground', 'ground'),
    'stone_button': ('stone, decorative', 'decor'),
    'tall_seagrass': ('tall seaweed found underwater', 'water'),
    'vine': ('vine hanging off leaves, decorative', 'decor'),
    'water': ('water, kelp, and other aquatic plants can grow in it', 'water')
}
# 2. Open a file in 'wb' mode (Write Binary)
with open('output\\bert_embeddings\\swamp\\aliases.pkl', 'wb') as f:
    # 3. Save the object to the file
    pickle.dump(aliases, f)

print("File saved successfully!")