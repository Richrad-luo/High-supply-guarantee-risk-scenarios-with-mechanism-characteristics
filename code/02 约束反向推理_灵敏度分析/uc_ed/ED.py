import gurobipy as gp
from gurobipy import *
from gurobipy import GRB

import Data31 as d
import UC as u

model = gp.Model('ED模型')

# 变量声明
p = model.addVars(d.unit_num, d.time_num, name = '发电功率')
c = model.addVars(d.unit_num, d.time_num, name = '燃料成本')

# 目标函数
sum_s = 0
for i_unit in range(d.unit_num):
    for i_time in range(d.time_num):
        sum_s += u.s_UC[i_unit][i_time]
model.setObjective(sum_s + quicksum(c))

# 约束

# 燃料成本
for i_time in range(d.time_num):
    for i_unit in range(d.unit_num):
        for i_seg in range(d.fuel_cost_segnum[i_unit]):
            model.addConstr(c[i_unit, i_time] >= d.fuel_cost_linearA[i_unit][i_seg] * p[i_unit, i_time] + d.fuel_cost_linearB[i_unit][i_seg] * u.z_UC[i_unit][i_time])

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
        model.addConstr(p[i_unit, i_time] <= d.pu[i_unit] * u.z_UC[i_unit][i_time])
        model.addConstr(p[i_unit, i_time] >= d.pd[i_unit] * u.z_UC[i_unit][i_time])

# 备用约束
for i_time in range(d.time_num):
    model.addConstr(quicksum((u.z_UC[i_unit][i_time] * d.pu[i_unit] - p[i_unit, i_time]) for i_unit in range(d.unit_num)) >= d.reserve_p[i_time])
    model.addConstr(quicksum((p[i_unit, i_time] - u.z_UC[i_unit][i_time] * d.pd[i_unit]) for i_unit in range(d.unit_num)) >= d.reserve_n[i_time])

# 爬升约束
for i_time in range(1, d.time_num):
    for i_unit in range(d.unit_num):
        model.addConstr(p[i_unit, i_time] - p[i_unit, i_time - 1] <= d.ramp_limit[i_unit] + d.pu[i_unit] * (2 - u.z_UC[i_unit][i_time] - u.z_UC[i_unit][i_time - 1]))
        model.addConstr(p[i_unit, i_time] - p[i_unit, i_time - 1] >= -d.ramp_limit[i_unit] - d.pu[i_unit] * (2 - u.z_UC[i_unit][i_time] - u.z_UC[i_unit][i_time - 1]))

file = open('EDresult.txt', 'w')

# 问题求解
model.Params.LogToConsole = True
model.Params.MIPGap = 0.001

try:
    model.optimize()
except gp.GurobiError:
    print('Optimize failed due to non-convexity')

print('Optimal Objective Value', model.objVal, file = file)

print('机组出力', file = file)
for i_unit in range(d.unit_num):
    for i_time in range(d.time_num):
        print('%.1f' % p[i_unit, i_time].X, end = ' ', file = file)
    print(file = file)

file.close()