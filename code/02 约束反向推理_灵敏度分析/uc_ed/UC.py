import gurobipy as gp
from gurobipy import *
from gurobipy import GRB

import Data31 as d

model = gp.Model('UC模型')

# 变量声明
z = model.addVars(d.unit_num, d.time_num, vtype = gp.GRB.BINARY, name = '开关机状态')
s = model.addVars(d.unit_num, d.time_num, name = '启停成本')
p = model.addVars(d.unit_num, d.time_num, name = '发电功率')
c = model.addVars(d.unit_num, d.time_num, name = '燃料成本')

# 目标函数
model.setObjective(quicksum(s) + quicksum(c))

# 约束

# 燃料成本
for i_time in range(d.time_num):
    for i_unit in range(d.unit_num):
        for i_seg in range(d.fuel_cost_segnum[i_unit]):
            model.addConstr(c[i_unit, i_time] >= d.fuel_cost_linearA[i_unit][i_seg] * p[i_unit, i_time] + d.fuel_cost_linearB[i_unit][i_seg] * z[i_unit, i_time])

# 负荷平衡约束
for i_time in range(d.time_num):
    model.addConstr(quicksum(p[i_unit, i_time] for i_unit in range(d.unit_num)) == d.load_total[i_time])

# 传输安全约束
for i_time in range(d.time_num):
    for i_line in range(d.line_num):
        model.addConstr(quicksum((d.gamma[i_line][d.unit_pos[i_unit] - 1] * p[i_unit, i_time]) for i_unit in range(d.unit_num)) - quicksum((d.gamma[i_line][d.load_pos[i_load] - 1] * d.loads[i_load][i_time]) for i_load in range(d.load_num)) <= d.line_limit[i_line])
        model.addConstr(quicksum((d.gamma[i_line][d.unit_pos[i_unit] - 1] * p[i_unit, i_time]) for i_unit in range(d.unit_num)) - quicksum((d.gamma[i_line][d.load_pos[i_load] - 1] * d.loads[i_load][i_time]) for i_load in range(d.load_num)) >= -d.line_limit[i_line])

# 发电能力约束
for i_time in range(d.time_num):
    for i_unit in range(d.unit_num):
        model.addConstr(p[i_unit, i_time] <= d.pu[i_unit] * z[i_unit, i_time])
        model.addConstr(p[i_unit, i_time] >= d.pd[i_unit] * z[i_unit, i_time])

# 备用约束
for i_time in range(d.time_num):
    model.addConstr(quicksum((z[i_unit, i_time] * d.pu[i_unit] - p[i_unit, i_time]) for i_unit in range(d.unit_num)) >= d.reserve_p[i_time])
    model.addConstr(quicksum((p[i_unit, i_time] - z[i_unit, i_time] * d.pd[i_unit]) for i_unit in range(d.unit_num)) >= d.reserve_n[i_time])

# 爬升约束
for i_time in range(1, d.time_num):
    for i_unit in range(d.unit_num):
        model.addConstr(p[i_unit, i_time] - p[i_unit, i_time - 1] <= d.ramp_limit[i_unit] + d.pu[i_unit] * (2 - z[i_unit, i_time] - z[i_unit, i_time - 1]))
        model.addConstr(p[i_unit, i_time] - p[i_unit, i_time - 1] >= -d.ramp_limit[i_unit] - d.pu[i_unit] * (2 - z[i_unit, i_time] - z[i_unit, i_time - 1]))

# 启动费用约束
for i_unit in range(d.unit_num):
    model.addConstr(s[i_unit, 0] >= d.startup_cost[i_unit] * (z[i_unit, 0] - d.z_init[i_unit]))
for i_time in range(1, d.time_num):
    for i_unit in range(d.unit_num):
        model.addConstr(s[i_unit, i_time] >= d.startup_cost[i_unit] * (z[i_unit, i_time] - z[i_unit, i_time - 1]))

# 最小开关机时间约束
for i_unit in range(d.unit_num):
    ton = d.min_up_time[i_unit]
    if ton > 1:
        model.addConstr(quicksum(z[i_unit, i_time] for i_time in range(ton)) >= ton * (z[i_unit, 0] - d.z_init[i_unit]))
        for tao in range(1, d.time_num - ton + 1):
            model.addConstr(quicksum(z[i_unit, tao + i_time] for i_time in range(ton)) >= ton * (z[i_unit, tao] - z[i_unit, tao - 1]))
        for tao in range(d.time_num - ton + 1, d.time_num):
            model.addConstr(quicksum((z[i_unit, tao + i_time] - z[i_unit, tao] + z[i_unit, tao - 1]) for i_time in range(d.time_num - tao)) >= 0)
    toff = d.min_down_time[i_unit]
    if toff > 1:
        model.addConstr(quicksum((1 - z[i_unit, i_time]) for i_time in range(toff)) >= toff * (d.z_init[i_unit] - z[i_unit, 0]))
        for tao in range(1, d.time_num - toff + 1):
            model.addConstr(quicksum((1 - z[i_unit, tao + i_time]) for i_time in range(toff)) >= toff * (z[i_unit, tao - 1] - z[i_unit, tao]))
        for tao in range(d.time_num - toff + 1, d.time_num):
            model.addConstr(quicksum((1 - z[i_unit, tao + i_time] + z[i_unit, tao] - z[i_unit, tao - 1]) for i_time in range(d.time_num - tao)) >= 0)

file = open('UCresult.txt', 'w')

# 问题求解
model.Params.LogToConsole = True
model.Params.MIPGap = 0.001

try:
    model.optimize()
except gp.GurobiError:
    print('Optimize failed due to non-convexity')

print('Optimal Objective Value', model.objVal, file = file)

print('开关机状态', file = file)
z_UC = [[] for _ in range(d.unit_num)]
for i_unit in range(d.unit_num):
    for i_time in range(d.time_num):
        z_UC[i_unit].append(z[i_unit, i_time].X)
        print('%d' % z[i_unit, i_time].X, end = ' ', file = file)
    print(file = file)

print('机组出力', file = file)
for i_unit in range(d.unit_num):
    for i_time in range(d.time_num):
        print('%.1f' % p[i_unit, i_time].X, end = ' ', file = file)
    print(file = file)

print('启停费用', file = file)
s_UC = [[] for _ in range(d.unit_num)]
for i_unit in range(d.unit_num):
    for i_time in range(d.time_num):
        s_UC[i_unit].append(s[i_unit, i_time].X)
        print('%.1f' % s[i_unit, i_time].X, end = ' ', file = file)
    print(file = file)

file.close()