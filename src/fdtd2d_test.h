#pragma once
#include<iostream>
#include<vector>
#include<cmath>
#include<chrono>
//#include<opencv2/opencv.hpp>
const double C0 = 299792458.0;
//const double C0=299892458.0;
const double MU0=4.0*M_PI*1e-7;
const double EPS0 =8.8541878e-12;
const double Z0 = sqrt(MU0 / EPS0); 
class FDTD_2d_tmz{
public :
        int Nx , Ny;
        double dx,dy;
        double dt;
        std::vector<double>Ez;
        std::vector<double>Hx;
        std::vector<double>Hy;    
            double Ch;
            double Ce;
    FDTD_2d_tmz(int Nx,int Ny,double m_size );
             inline int idx(int i, int j)const {if (i < 0 || i >= Nx || j < 0 || j >= Ny ) {
        throw std::out_of_range("Grid index out of bounds"); // 抛出异常方便测试
            }
            return j*Nx+i;}
            void update();
            void set_source(int i, int j, double val); 
            double get_ez(int i, int j) const;
    };
        

    