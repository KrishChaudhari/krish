package tests;

import base.BaseTest;
import com.aventstack.extentreports.Status;
import org.apache.log4j.Logger;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;
import pages.LoanCalculatorPage;
import utils.ExcelUtils;
import utils.RetryAnalyzer;

import java.util.*;

public class LoanCalculatorTest extends BaseTest {
    private static final Logger log = Logger.getLogger(LoanCalculatorTest.class);

    // DataProvider: fetch test data from Excel sheet "LoanCalculator"
    @DataProvider(name = "loanCalcData")
    public Object[][] loanCalcData() {
        List<Map<String,String>> rows = ExcelUtils.getAllRows("LoanCalculator");
        Object[][] data = new Object[rows.size()][1];
        for (int i = 0; i < rows.size(); i++) {
            data[i][0] = rows.get(i);
        }
        return data;
    }

    // Test method for Loan Calculator
    @Test(dataProvider = "loanCalcData", retryAnalyzer = RetryAnalyzer.class)
    public void testLoanCalculator(Map<String, String> data) {
        try {
            LoanCalculatorPage loanCalc = new LoanCalculatorPage(driver);
            log.info("Opening Loan Calculator");
            loanCalc.openLoanCalculator();

            // Input values from Excel
            loanCalc.setLoanAmount(data.get("LoanAmount"));
            loanCalc.setLoanInterest(data.get("Interest Rate"));
            loanCalc.setLoanTenure(data.get("Tenure"));
            loanCalc.setLoanFees(data.get("Fees"));
            loanCalc.selectLoanScheme();
            loanCalc.scrollToYear2026();
            loanCalc.clickYear2025();

            // Extract results
            String[] values = loanCalc.getFirstMonthRow2025();
            log.info("Extracted Principal=" + values[0] + ", Interest=" + values[1]);

            // Write results back to Excel
            ExcelUtils.writeResult("LoanCalculator", 1, values[0], values[1]);

            test.log(Status.PASS, "Loan Calculator -> Principal: " + values[0] + " | Interest: " + values[1]);

        } catch (Exception e) {
            test.log(Status.FAIL, "Loan Calculator Test Failed: " + e.getMessage());
            log.error("Loan Calculator Test Failed", e);
            Assert.fail("Loan Calculator Test Failed", e);
        }
    }
}
