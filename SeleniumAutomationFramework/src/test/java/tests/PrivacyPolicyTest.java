package tests;

import java.util.Set;
import pages.HomePage;
import pages.LoginPage;
import config.ConfigReader;
import utils.ExcelUtils;
import base.BaseTest;

public class PrivacyPolicyTest extends BaseTest {

    public static void main(String[] args) {
        PrivacyPolicyTest pp = new PrivacyPolicyTest();
        pp.setUp("PrivacyPolicyTest");

        try {
            HomePage homePage = new HomePage(pp.driver);
            homePage.clickSignIn();
            pp.test.info("Clicked Sign In");

            LoginPage loginPage = new LoginPage(pp.driver);
            loginPage.clickPrivacyPolicy();
            pp.test.info("Clicked Privacy Policy link");

            pp.handlePrivacyPolicyValidation();

        } catch (Exception e) {
            pp.test.fail("Exception occurred: " + e.getMessage());
            pp.captureFailure("PrivacyPolicyTest_Exception");
        } finally {
            pp.tearDown();
        }
    }

    private void handlePrivacyPolicyValidation() {
        String parentWindow = driver.getWindowHandle();
        Set<String> allWindows = driver.getWindowHandles();

        String expectedUrl = ConfigReader.getProperty("privacyPolicyUrl");
        String actualUrl = "";
        String openedInNewTab = "NO";
        String result = "FAIL";
        String testCaseId = "TC_PP_01";

        if (allWindows.size() > 1) {
            openedInNewTab = "YES";

            for (String handle : allWindows) {
                if (!handle.equals(parentWindow)) {
                    driver.switchTo().window(handle);
                    actualUrl = driver.getCurrentUrl();

                    if (actualUrl.toLowerCase().contains(expectedUrl.toLowerCase())) {
                        result = "PASS";
                    } else {
                        result = "FAIL";
                        captureFailure("PrivacyPolicyTest_Failure");
                    }

                    driver.close();
                    driver.switchTo().window(parentWindow);
                }
            }
        } else {
            actualUrl = driver.getCurrentUrl();

            if (actualUrl.toLowerCase().contains(expectedUrl.toLowerCase())) {
                result = "FAIL";
                captureFailure("PrivacyPolicyTestOpenedIn_SameTab");
            } else {
                result = "FAIL";
                captureFailure("PrivacyPolicyTestNotOpenedIn_SameTab");
            }
        }

       
        String resultLine = "TestCaseID=" + testCaseId + "\n"
                + "ExpectedURL=" + expectedUrl + "\n"
                + "ActualURL=" + actualUrl + "\n"
                + "OpenedInNewTab=" + openedInNewTab + "\n"
                + "Result=" + result;

        
        System.out.println(resultLine);

        
        if ("PASS".equals(result)) {
            test.pass(resultLine);
        } else {
            test.fail(resultLine);
        }

        
        ExcelUtils.writePrivacyPolicyResult(
            1, testCaseId, expectedUrl, actualUrl, openedInNewTab, result
        );
    }
}
