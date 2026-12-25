-- Drive Scott's qubit entity at its measurement and correction clock edges.
library ieee;
use ieee.std_logic_1164.all;
use std.textio.all;

entity replay is
    generic (lanes : positive);
end entity;

architecture test of replay is
    signal sample, correct, reset : std_logic := '0';
    signal words : std_logic_vector(16*lanes-1 downto 0);
    signal meas, settings : std_logic_vector(lanes-1 downto 0);
    signal frames : std_logic_vector(2*lanes+1 downto 0);
    signal padded : std_logic_vector(lanes+1 downto 0);
begin
    padded <= '0' & meas & '0';
    frames(1 downto 0) <= "00";
    lanes_gen: for i in 0 to lanes-1 generate
        signal below : std_logic_vector(1 downto 0);
    begin
        bottom: if i=lanes-1 generate
            below <= "00";
        end generate;
        interior: if i<lanes-1 generate
            below <= frames(2*i+5 downto 2*i+4);
        end generate;
        uut: entity work.qubit port map (
            clk_s => sample, clk_r => correct, clk_p => '0',
            enable => '1', reset => reset,
            m_0 => padded(i+2), m_1 => padded(i+1), m_2 => padded(i),
            prog => words(16*i+15 downto 16*i),
            ops_above => frames(2*i+1 downto 2*i), ops_below => below,
            ops => frames(2*i+3 downto 2*i+2), s => settings(i));
    end generate;
    process
        file vectors : text open read_mode is "vectors.txt";
        variable buf : line;
        variable rst : std_logic;
        variable instr : std_logic_vector(words'range);
        variable bits, signs : std_logic_vector(settings'range);
        variable expected : std_logic_vector(2*lanes-1 downto 0);
        variable tick : natural := 0;
    begin
        while not endfile(vectors) loop
            readline(vectors,buf);
            read(buf,rst); hread(buf,instr); read(buf,bits); read(buf,signs); read(buf,expected);
            reset <= rst; words <= instr; meas <= bits;
            wait for 1 ns; sample <= '1'; wait for 1 ns;
            if rst = '0' then
                assert settings = signs and frames(2*lanes+1 downto 2) = expected
                    report "Controller mismatch at vector " & integer'image(tick) severity failure;
            end if;
            sample <= '0'; correct <= '1'; wait for 1 ns; correct <= '0';
            tick := tick + 1;
        end loop;
        assert tick > 0 severity failure;
        wait;
    end process;
end architecture;
